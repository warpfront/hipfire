#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# hipfire — see LICENSE and NOTICE in the project root.
"""Run the unit tests (lib + bin targets) of the workspace crates a diff touches.

    scripts/dev/test-changed.py [BASE] [--no-rdeps] [--all] [--dry-run] [-- NEXTEST_ARGS...]

The diff is BASE's merge-base with HEAD against the working tree, plus untracked
files (BASE defaults to origin/beta). The selected crates run under
`cargo nextest run`, which runs every test of every selected binary in parallel;
plain `cargo test` runs the binaries one after the other. A crate is selected when:

- it owns a changed file (the file is under the crate directory);
- it depends on a selected crate, so the change can break its tests. A normal or
  build dependency propagates to the dependents of the dependent; a dev dependency
  adds the crate only, because its own library is unchanged. --no-rdeps drops this
  rule and runs only the crates that own a changed file;
- it embeds a changed file with `include_str!` or `include_bytes!` and a literal
  path (resolved against the including file). The file is part of its library, so it
  counts as owning the file and its dependents are added;
- its src/ has a changed path as a word, or a directory above it (a test that reads
  another crate's source, docs/ or kernels/ at run time). A word is a run of
  [A-Za-z0-9_.-] with at least one `/`; leading `./` and `../` are dropped, so the
  repo-relative path matches with or without `crates/`, at a path boundary. A
  directory counts with two or more segments (`docs/configs`). A test that joins
  path parts at run time is not found. The crate is added without its dependents;
- it is railgun-cert and a .rs file changed (AGENTS.md § 0 rule 7: its recording
  inventory test scans every crate).

A change to Cargo.toml, Cargo.lock, .cargo/ or the nextest profile can alter any
crate, so it selects the whole workspace. Changed files that no crate owns, embeds or
names (docs, scripts, ...) are listed: no test here covers them.

Other behaviour:
- Tests build with the `ci` cargo profile of Cargo.toml, as CI does: opt-level 3 for
  the crates with CPU oracle tests, debug assertions on. At opt-level 0 one
  hipfire-runtime test takes 9 minutes, and it is the longest test of the workspace.
  Run `-- --cargo-profile dev` to build with the dev profile instead.
- Every failure is reported (--no-fail-fast), also on a base without .config/nextest.toml.
- ROCR_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES default to -1: these are CPU tests,
  and with a GPU visible some qwen4 lib tests take the GPU path and fail. Set
  either variable yourself to override. A run that hides the GPU needs no halo lock.
- The full suite stays in CI (.github/workflows/ci.yml): integration tests, the
  structural gates and the GPU-free shards are not run here.
"""
import argparse
import functools
import json
import os
import posixpath
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORD = r"[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)+"  # a path-like word: at least one `/`
LEADING_DOTS = re.compile(r"^(\.{1,2}/)+")
INCLUDE = re.compile(r'include_(?:str|bytes)!\(\s*"([^"]+)"')
WORKSPACE_WIDE = ("Cargo.toml", "Cargo.lock", ".cargo/", ".config/nextest.toml", "rust-toolchain")


def out(*cmd, stdin=None, ok=(0,)):
    r = subprocess.run(cmd, cwd=ROOT, input=stdin, capture_output=True, text=True)
    if r.returncode not in ok:
        sys.exit(f"test-changed: {' '.join(cmd)}: {r.stderr.strip()}")
    return r.stdout


def changed_files(base):
    merge_base = out("git", "merge-base", base, "HEAD").strip()
    # --no-renames lists the old path too, so a crate that loses a file is selected.
    files = out("git", "diff", "--name-only", "--no-renames", merge_base).splitlines()
    files += out("git", "ls-files", "--others", "--exclude-standard").splitlines()
    return sorted(set(files))


def workspace_packages():
    meta = json.loads(out("cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"))
    return {
        p["name"]: (
            Path(p["manifest_path"]).parent.relative_to(ROOT).as_posix(),
            p["dependencies"],
            any("lib" in t["kind"] for t in p["targets"]),
        )
        for p in meta["packages"]
    }


def owner(pkgs, path):
    owners = [n for n, (d, *_) in pkgs.items() if path.startswith(d + "/")]
    return max(owners, key=lambda n: len(pkgs[n][0])) if owners else None  # nested crate wins


def with_dependents(pkgs, selected):
    result, seen, frontier = set(selected), set(selected), set(selected)
    while frontier:
        kinds = {n: {d["kind"] for d in deps if d["name"] in frontier} for n, (_, deps, _) in pkgs.items()}
        result |= {n for n, k in kinds.items() if k}
        frontier = {n for n, k in kinds.items() if k - {"dev"}} - seen
        seen |= frontier
    return result


def src_references(pkgs, files):
    """(embedders, readers, covered): the crates whose src/ embeds a changed file,
    the crates whose src/ names it, and the changed files that one of them covers."""
    crate_of = functools.lru_cache(None)(lambda path: owner(pkgs, posixpath.dirname(path) + "/."))

    def prefixes(path):  # the path and the directories above it, two or more segments
        parts = path.split("/")
        return {"/".join(parts[:n]) for n in range(2, len(parts) + 1)}

    by_word = {}
    for f in files:
        for word in prefixes(f) | prefixes(f.removeprefix("crates/")):
            by_word.setdefault(word, []).append(f)
    readers, covered = set(), set()
    # -o prints each match as `path:word`; one pass over src/ however many files changed.
    grep = out("git", "grep", "--untracked", "-oE", WORD, "--", "crates/*/src/*", ok=(0, 1))  # 1: no match
    for line in grep.splitlines():
        path, word = line.split(":", 1)
        hit = by_word.get(LEADING_DOTS.sub("", word))
        if hit:
            readers.add(crate_of(path))
            covered.update(hit)
    embedders = set()
    sources = out("git", "grep", "--untracked", "-lE", "include_(str|bytes)!", "--", "crates/*/src/*", ok=(0, 1)).split()
    for path in sources:
        for rel in INCLUDE.findall((ROOT / path).read_text(errors="ignore")):
            target = posixpath.normpath(posixpath.join(posixpath.dirname(path), rel))
            if target in files:
                embedders.add(crate_of(path))
                covered.add(target)
    return embedders - {None}, readers - {None}, covered


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("base", nargs="?", default="origin/beta")
    ap.add_argument("--no-rdeps", action="store_true", help="run only the crates that own a changed file")
    ap.add_argument("--all", action="store_true", help="run the whole workspace")
    ap.add_argument("--dry-run", action="store_true", help="print the selection and the command only")
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    args, nextest_args = ap.parse_args(argv[:cut]), argv[cut + 1 :]  # after --: for `cargo nextest run`

    pkgs = workspace_packages()
    files = changed_files(args.base)
    whole = args.all or any(f.startswith(WORKSPACE_WIDE) for f in files)
    files = [f for f in files if not f.startswith(WORKSPACE_WIDE)]
    embedders, readers, covered = src_references(pkgs, set(files)) if files else (set(), set(), set())
    selected = {owner(pkgs, f) for f in files} - {None} | embedders
    if not args.no_rdeps:
        selected = with_dependents(pkgs, selected)
    selected |= readers
    if any(f.endswith(".rs") for f in files):
        selected.add("railgun-cert")  # AGENTS.md § 0 rule 7: its inventory test scans every crate
    unowned = [f for f in files if owner(pkgs, f) is None and f not in covered]

    print(f"base {args.base}: {len(files)} changed files", file=sys.stderr)
    if unowned:
        print(f"no test here covers {len(unowned)} changed files (first: {unowned[0]})", file=sys.stderr)
    if whole:
        scope, why = ["--workspace"], "whole workspace"
    elif selected:
        scope, why = [a for n in sorted(selected) for a in ("-p", n)], " ".join(sorted(selected))
    else:
        print("no crate selected: nothing to run", file=sys.stderr)
        return 0
    print(f"crates: {why}", file=sys.stderr)

    profile = [] if any(a.startswith("--cargo-profile") for a in nextest_args) else ["--cargo-profile", "ci"]
    # --lib fails when no selected crate has a library target (hipfire-cli, daemon, tui, xtask).
    kinds = ["--bins"] if not whole and not any(pkgs[n][2] for n in selected) else ["--lib", "--bins"]
    cmd = ["cargo", "nextest", "run", *scope, *kinds, "--no-tests=pass", "--no-fail-fast", *profile, *nextest_args]
    print("+ " + " ".join(cmd), file=sys.stderr)
    if args.dry_run:
        return 0
    env = dict(os.environ)
    env.setdefault("ROCR_VISIBLE_DEVICES", "-1")
    env.setdefault("HIP_VISIBLE_DEVICES", "-1")
    return subprocess.run(cmd, cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
