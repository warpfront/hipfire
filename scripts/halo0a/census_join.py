#!/usr/bin/env python3
"""Halo0a exact-object census. usage:
  census_join.py <audit.err> <ledger-dir> <ctx> <objects-dir> <census.json>
Parses the HIPFIRE_MODULE_LOAD_AUDIT lines of one cold run (same semantics as the I1
parse_census.py: provenance line -> load -> get_function), joins every symbol of the
stock and frozen ledgers to the module / object sha256 that provided it, archives every
loaded code object with its radiowave sidecar into <objects-dir> (named <sha256>.<ext>),
and writes census.json: body -> symbol -> {launches, module, origin, object_sha256, ...}."""
import hashlib, json, os, shutil, sys

err_path, ldir, ctx, objdir, out = sys.argv[1:6]
os.makedirs(objdir, exist_ok=True)
pending = None
handles = {}
sym_mod = {}
for ln in open(err_path, errors="replace").read().splitlines():
    if not ln.startswith("HIPFIRE_MODULE_LOAD_AUDIT\t"):
        continue
    f = ln.split("\t")
    kind = f[1]
    if kind in ("hip", "embedded"):
        pending = (kind, json.loads(f[2]))
    elif kind in ("load", "load_data"):
        k, j = pending if pending else (None, {})
        rec = {"origin": "hipcc" if k == "hip" else ("native_embedded" if k == "embedded" else "unknown"),
               "module": j.get("module"), "first_symbol": j.get("symbol")}
        if k == "hip":
            p = j["object"]
            data = open(p, "rb").read()
            rec["object_host_path"] = p
            rec["object_sha256"] = hashlib.sha256(data).hexdigest()
            rec["source_sha256"] = j.get("source_sha256")
            ext = os.path.splitext(p)[1] or ".bin"
            dst = os.path.join(objdir, rec["object_sha256"] + ext)
            if not os.path.exists(dst):
                shutil.copy2(p, dst)
            side = p.rsplit(".", 1)[0] + ".radiowave.json"
            rec["radiowave_sidecar"] = None
            if os.path.exists(side):
                sdst = os.path.join(objdir, rec["object_sha256"] + ".radiowave.json")
                shutil.copy2(side, sdst)
                rec["radiowave_sidecar"] = os.path.basename(sdst)
                rec["radiowave_sidecar_sha256"] = hashlib.sha256(open(side, "rb").read()).hexdigest()
            rec["archived_as"] = os.path.basename(dst)
        elif k == "embedded":
            rec["object_sha256"] = j.get("image_sha256")
            rec["archived_as"] = None  # embedded image: no file on disk (sha256 only)
        handles[f[2]] = rec
        pending = None
    elif kind == "get_function":
        rec = handles.get(f[2])
        if rec is not None:
            sym_mod.setdefault(f[3], rec)

census = {"ctx": int(ctx), "audit_log": os.path.basename(err_path), "bodies": {}}
unjoined = []
for body in ("stock", "frozen"):
    counts = {}
    for ln in open(os.path.join(ldir, f"ledger-{body}-ctx{ctx}.jsonl")):
        k = json.loads(ln)["k"]
        counts[k] = counts.get(k, 0) + 1
    nodes = {}
    for s, n in sorted(counts.items()):
        r = sym_mod.get(s)
        if r is None:
            unjoined.append((body, s))
        nodes[s] = {"launches": n,
                    "module": r["module"] if r else None,
                    "origin": r["origin"] if r else None,
                    "object_sha256": r.get("object_sha256") if r else None,
                    "source_sha256": r.get("source_sha256") if r else None,
                    "archived_as": r.get("archived_as") if r else None,
                    "radiowave_sidecar": r.get("radiowave_sidecar") if r else None}
    census["bodies"][body] = {"launches": sum(counts.values()), "unique_symbols": len(counts), "nodes": nodes}
census["modules"] = sorted({json.dumps({k: v for k, v in r.items() if k != "symbols"}, sort_keys=True)
                            for r in handles.values()})
census["modules"] = [json.loads(x) for x in census["modules"]]
census["unjoined_symbols"] = unjoined
json.dump(census, open(out, "w"), indent=1)
for body, b in census["bodies"].items():
    print(f'{body}: {b["launches"]} launches, {b["unique_symbols"]} symbols')
    for s, n in b["nodes"].items():
        print(f'  {n["launches"]:5} {s:56} {n["module"]} [{n["origin"]}] {str(n["object_sha256"])[:12]}')
print("unjoined:", len(unjoined))
