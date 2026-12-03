#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kaden Schutt
# hipfire — see LICENSE and NOTICE in the project root.
"""CPU-only ISA class check of code objects (SMEM-RAW follow-up V2).

For every ELF code object under --objects (files `*.hsaco`, `*.co`, `*.o`, `*.bin` or any ELF), disassemble with
llvm-objdump (--mcpu from --arch) and, per kernel symbol matching --symbols, record:
  * every store mnemonic (global/flat/scratch/buffer/ds/s_store) with its operands' cache-policy modifiers,
  * counts of `prefetch`, `s_dcache*`, and of `scope:` / `th:` / `glc` / `slc` / `dlc` on stores,
  * every `s_load*` with its base SGPR pair, grouped; the base pair that the FIRST s_load of the kernel uses is taken
    as the kernarg-segment pointer [INFERENCE: user SGPR layout not decoded], loads from any other base are listed.
Writes TSV `--out/<arch>.isa-class.tsv` (one row per object/symbol) and `--out/<arch>.isa-class.flags.tsv` (every
flagged line). Exit 1 if any store carries a cache-policy operand, any prefetch or s_dcache* is present.
Object sha256 is printed so a row can be tied to a census entry's `artifact_sha256` (the capture names objects by
digest; match by sha256 of the object file or of the bundled member).
"""
import argparse
import hashlib
import os
import re
import subprocess
import sys

OBJDUMP = os.environ.get("LLVM_OBJDUMP", "/opt/rocm/llvm/bin/llvm-objdump")
STORE = re.compile(r"^\s*(?:[0-9a-f]+:\s+)?((?:global|flat|scratch|buffer|ds|s)_(?:store|write|atomic)\w*)\s*(.*)")
SLOAD = re.compile(r"^\s*(?:[0-9a-f]+:\s+)?(s_(?:buffer_)?load\w*)\s+(\S+),\s*(s\[\d+:\d+\]|s\d+|\S+)")
POLICY = re.compile(r"\b(scope:\S+|th:\S+|glc|slc|dlc)\b")
FUNC = re.compile(r"^[0-9a-f]+ <([^>]+)>:")


def is_elf(path):
    try:
        return open(path, "rb").read(4) == b"\x7fELF"
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--objects", required=True)
    ap.add_argument("--arch", default="gfx1100")
    ap.add_argument("--symbols", default=".*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    want = re.compile(a.symbols)
    os.makedirs(a.out, exist_ok=True)
    rows, flags = [], []
    for root, _, files in os.walk(a.objects):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            if not is_elf(p):
                continue
            sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
            r = subprocess.run([OBJDUMP, "-d", f"--mcpu={a.arch}", p], capture_output=True, text=True)
            if r.returncode:
                print(f"skip {p}: objdump rc={r.returncode}", file=sys.stderr)
                continue
            sym, cur = None, None
            for line in r.stdout.splitlines():
                m = FUNC.match(line)
                if m:
                    sym = m.group(1)
                    cur = None
                    if want.search(sym):
                        cur = dict(obj=p, sha=sha, sym=sym, stores={}, prefetch=0, dcache=0, policy_stores=0,
                                   sloads={}, first_base=None)
                        rows.append(cur)
                    continue
                if cur is None:
                    continue
                low = line.lower()
                if "prefetch" in low:
                    cur["prefetch"] += 1
                    flags.append((cur["sym"], "prefetch", line.strip()))
                if re.search(r"\bs_dcache\w*", low):
                    cur["dcache"] += 1
                    flags.append((cur["sym"], "s_dcache", line.strip()))
                s = STORE.match(line)
                if s:
                    cur["stores"][s.group(1)] = cur["stores"].get(s.group(1), 0) + 1
                    if POLICY.search(s.group(2)):
                        cur["policy_stores"] += 1
                        flags.append((cur["sym"], "store-policy", line.strip()))
                l = SLOAD.match(line)
                if l:
                    base = l.group(3)
                    if cur["first_base"] is None:
                        cur["first_base"] = base
                    cur["sloads"].setdefault(base, []).append(line.strip())
    arch = a.arch
    with open(os.path.join(a.out, f"{arch}.isa-class.tsv"), "w") as f:
        f.write("symbol\tobject_sha256\tstore_mnemonics\tprefetch\ts_dcache\tpolicy_stores\tkernarg_base_guess\tnon_kernarg_s_loads\tobject\n")
        for r in rows:
            other = {b: v for b, v in r["sloads"].items() if b != r["first_base"]}
            f.write("\t".join([
                r["sym"], r["sha"],
                ",".join(f"{k}x{v}" for k, v in sorted(r["stores"].items())) or "-",
                str(r["prefetch"]), str(r["dcache"]), str(r["policy_stores"]),
                str(r["first_base"]),
                ";".join(f"{b}:{len(v)}" for b, v in sorted(other.items())) or "-",
                r["obj"]]) + "\n")
    with open(os.path.join(a.out, f"{arch}.isa-class.flags.tsv"), "w") as f:
        f.write("symbol\tkind\tline\n")
        for sy, k, ln in flags:
            f.write(f"{sy}\t{k}\t{ln}\n")
        for r in rows:
            for b, v in r["sloads"].items():
                if b != r["first_base"]:
                    for ln in v:
                        f.write(f"{r['sym']}\ts_load-nonfirst-base\t{ln}\n")
    print(f"{len(rows)} kernel symbols, {len(flags)} policy/prefetch/dcache flags")
    sys.exit(1 if flags else 0)


if __name__ == "__main__":
    main()
