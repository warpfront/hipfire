#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kaden Schutt
# hipfire — see LICENSE and NOTICE in the project root.
"""CPU-only ISA class check of code objects (SMEM-RAW follow-up V2).

For every ELF code object under --objects (files `*.hsaco`, `*.co`, `*.o`, `*.bin` or any ELF), disassemble with
llvm-objdump (--mcpu from --arch) and, per kernel symbol matching --symbols, record:
  * every store mnemonic (global/flat/scratch/buffer/ds/s_store) with its operands' cache-policy modifiers,
  * the cache-control ops: data/scalar `prefetch` (`s_prefetch_data*`, `global_prefetch*`, ...), `s_prefetch_inst*`
    (counted separately), `s_dcache*`, scalar stores, and `scope:` / `th:` / `glc` / `slc` / `dlc` on stores,
  * the ONE allowlisted op `s_set_inst_prefetch_distance` (exact mnemonic; instruction-cache prefetch setting that
    the compiler emits around loops; counted, never a flag),
  * every `s_load*` with its base SGPR pair, grouped; the base pair that the FIRST s_load of the kernel uses is taken
    as the kernarg-segment pointer [INFERENCE: user SGPR layout not decoded], loads from any other base are listed.
Writes TSV `--out/<arch>.isa-class.tsv` (one row per object/symbol) and `--out/<arch>.isa-class.flags.tsv` (every
flagged line). Exit 1 on any flag: a store with a cache-policy operand, any data/scalar prefetch, any
`s_prefetch_inst*`, any `s_dcache*`, any scalar store.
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
MNEM = re.compile(r"^\s*(?:[0-9a-f]+:\s+)?([a-z][a-z0-9_]*)")
INST_PREFETCH_CFG = "s_set_inst_prefetch_distance"


def elf_member(path, outdir):
    """The ELF to disassemble: the file itself, or the amdgcn member of a clang offload bundle (written under
    `outdir/elf/`; the bundle's sha256, not the member's, is what the corpus artifact digests name)."""
    try:
        data = open(path, "rb").read()
    except OSError:
        return None
    if data[:4] == b"\x7fELF":
        return path
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    if data[: len(magic)] != magic:
        return None
    n = int.from_bytes(data[24:32], "little")
    pos = 32
    for _ in range(n):
        off, size, tlen = (int.from_bytes(data[pos + 8 * k : pos + 8 * k + 8], "little") for k in range(3))
        triple = data[pos + 24 : pos + 24 + tlen].decode()
        pos += 24 + tlen
        if "amdgcn" in triple and size and data[off : off + 4] == b"\x7fELF":
            os.makedirs(os.path.join(outdir, "elf"), exist_ok=True)
            ep = os.path.join(outdir, "elf", os.path.basename(path) + ".elf")
            with open(ep, "wb") as f:
                f.write(data[off : off + size])
            return ep
    return None


def scan(text, want, obj, sha, rows, flags):
    """Scan one disassembly. Appends one row per kernel symbol matching `want` to `rows` and every flagged line to
    `flags` as (symbol, kind, line). Mnemonics are matched EXACTLY (first token of the instruction):
      * allowlisted, counted in `inst_prefetch_cfg`, never a flag: `s_set_inst_prefetch_distance` (a compiler-emitted
        loop-alignment setting of the instruction-cache prefetcher; it touches no data or scalar cache line);
      * flagged `prefetch-inst`, counted in `prefetch_inst`: any `s_prefetch_inst*` (gfx12 instruction prefetch);
      * flagged `prefetch`, counted in `prefetch`: every other mnemonic containing `prefetch` (`s_prefetch_data*`,
        `global_prefetch*`, ...);
      * flagged `s_dcache`: every `s_dcache*`;  flagged `scalar-store`: every `s_store*` / `s_buffer_store*`;
      * flagged `store-policy`: any store carrying a cache-policy modifier (scope: th: glc slc dlc).
    """
    cur = None
    for line in text.splitlines():
        m = FUNC.match(line)
        if m:
            sym = m.group(1)
            cur = None
            if want.search(sym):
                cur = dict(obj=obj, sha=sha, sym=sym, stores={}, prefetch=0, prefetch_inst=0, inst_prefetch_cfg=0,
                           dcache=0, scalar_stores=0, policy_stores=0, sloads={}, first_base=None)
                rows.append(cur)
            continue
        if cur is None:
            continue
        mn = MNEM.match(line)
        mnemonic = mn.group(1) if mn else ""
        if mnemonic == INST_PREFETCH_CFG:
            cur["inst_prefetch_cfg"] += 1
        elif mnemonic.startswith("s_prefetch_inst"):
            cur["prefetch_inst"] += 1
            flags.append((cur["sym"], "prefetch-inst", line.strip()))
        elif "prefetch" in mnemonic:
            cur["prefetch"] += 1
            flags.append((cur["sym"], "prefetch", line.strip()))
        if mnemonic.startswith("s_dcache"):
            cur["dcache"] += 1
            flags.append((cur["sym"], "s_dcache", line.strip()))
        if mnemonic.startswith(("s_store", "s_buffer_store")):
            cur["scalar_stores"] += 1
            flags.append((cur["sym"], "scalar-store", line.strip()))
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


def run(objects, arch, symbols, out):
    """Check every code object under `objects`; write the TSVs under `out`; return (rows, flags)."""
    want = re.compile(symbols)
    os.makedirs(out, exist_ok=True)
    rows, flags = [], []
    for root, _, files in os.walk(objects):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            ep = elf_member(p, out)
            if ep is None:
                continue
            sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
            r = subprocess.run([OBJDUMP, "-d", f"--mcpu={arch}", ep], capture_output=True, text=True)
            if r.returncode:
                print(f"skip {p}: objdump rc={r.returncode}", file=sys.stderr)
                continue
            scan(r.stdout, want, p, sha, rows, flags)
    with open(os.path.join(out, f"{arch}.isa-class.tsv"), "w") as f:
        f.write(
            "symbol\tobject_sha256\tstore_mnemonics\tprefetch_data\tprefetch_inst\tinst_prefetch_cfg_allowed\ts_dcache"
            "\tscalar_stores\tpolicy_stores\tkernarg_base_guess\tnon_kernarg_s_loads\tobject\n"
        )
        for r in rows:
            other = {b: v for b, v in r["sloads"].items() if b != r["first_base"]}
            f.write("\t".join([
                r["sym"], r["sha"],
                ",".join(f"{k}x{v}" for k, v in sorted(r["stores"].items())) or "-",
                str(r["prefetch"]), str(r["prefetch_inst"]), str(r["inst_prefetch_cfg"]), str(r["dcache"]),
                str(r["scalar_stores"]), str(r["policy_stores"]),
                str(r["first_base"]),
                ";".join(f"{b}:{len(v)}" for b, v in sorted(other.items())) or "-",
                r["obj"]]) + "\n")
    with open(os.path.join(out, f"{arch}.isa-class.flags.tsv"), "w") as f:
        f.write("symbol\tkind\tline\n")
        for sy, k, ln in flags:
            f.write(f"{sy}\t{k}\t{ln}\n")
        for r in rows:
            for b, v in r["sloads"].items():
                if b != r["first_base"]:
                    for ln in v:
                        f.write(f"{r['sym']}\ts_load-nonfirst-base\t{ln}\n")
    return rows, flags


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--objects", required=True)
    ap.add_argument("--arch", default="gfx1100")
    ap.add_argument("--symbols", default=".*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, flags = run(a.objects, a.arch, a.symbols, a.out)
    allowed = sum(r["inst_prefetch_cfg"] for r in rows)
    print(
        f"{len(rows)} kernel symbols, {len(flags)} flags (data/scalar prefetch, s_dcache, scalar store, "
        f"store policy); {allowed} allowlisted {INST_PREFETCH_CFG}"
    )
    sys.exit(1 if flags else 0)


if __name__ == "__main__":
    main()
