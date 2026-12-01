#!/usr/bin/env python3
"""Assemble the Halo slice-0a data bundle.
usage: make_bundle.py <j1 dir> <railgun-cert out dir (receipts/gfx1151/*.receipt.json)> <repo wt> <bundle out dir>
Inputs: J1 census.json + objects/ + ledger/, railgun-cert receipts of every J1 hipcc object, the repo's embedded
mix PM twins (kernels/inkling2_mix_pm_gfx1151/*.co + receipts). Output: manifest.json, objects/, receipts/,
ledger-frozen-ctxN.jsonl, ledger-meta-ctxN.json, arena-ctxN.bin."""
import hashlib, json, os, shutil, sys

j1, cert, wt, out = sys.argv[1:5]
os.makedirs(f"{out}/objects", exist_ok=True)
os.makedirs(f"{out}/receipts", exist_ok=True)
census = json.load(open(f"{j1}/census.json"))
nodes = census["bodies"]["frozen"]["nodes"]
sha = lambda b: hashlib.sha256(b).hexdigest()

# embedded PM twins: match by object sha
pm_dir = f"{wt}/kernels/inkling2_mix_pm_gfx1151"
pm_by_sha = {}
for f in sorted(os.listdir(pm_dir)):
    if f.endswith(".co"):
        b = open(f"{pm_dir}/{f}", "rb").read()
        pm_by_sha[sha(b)] = (f"{pm_dir}/{f}", f"{pm_dir}/{f[:-3]}.receipt.json")

objs = {}  # object sha -> entry
census_status = {}
report = []
for sym, n in sorted(nodes.items()):
    o = n["object_sha256"]
    if n["origin"] == "native_embedded":
        if o not in pm_by_sha:
            report.append(f"MISSING embedded object for {sym} {o}")
            continue
        path, rpath = pm_by_sha[o]
        ext, launcher = "co", "blob"
    else:
        path = f"{j1}/objects/{n['archived_as']}"
        rpath = f"{cert}/receipts/gfx1151/{o}.receipt.json"
        ext, launcher = "hsaco", "typed"
    if not os.path.exists(rpath):
        report.append(f"NO RECEIPT {sym} {o} ({rpath})")
        continue
    r = json.load(open(rpath))
    ks = [k for k in r["railgun"]["kernels"] if k["symbol"] == sym]
    if not ks:
        report.append(f"receipt of {o} has no kernel {sym}")
        continue
    status = ks[0]["status"]
    census_status[sym] = status
    report.append(f"{sym}: {status} ({n['origin']}, {n['module']}, {o[:12]})")
    e = objs.setdefault(o, {"module": n["module"], "path": path, "rpath": rpath, "ext": ext,
                            "sha256": o, "symbols": [], "launcher": launcher})
    if status == "proven":
        e["symbols"].append(sym)
SI = "gemv_mq4g256v2_multirow_r2"
manifest_objs = []
for o, e in sorted(objs.items()):
    if not e["symbols"]:
        continue
    dst = f"objects/{o}.{e['ext']}"
    shutil.copy2(e["path"], f"{out}/{dst}")
    shutil.copy2(e["rpath"], f"{out}/receipts/{o}.receipt.json")
    # the file's own digest must be the pin
    d = sha(open(f"{out}/{dst}", "rb").read())
    pin = o
    if d != o:
        report.append(f"WARNING pin {o} != file digest {d} for {e['module']} (using the file digest as pin)")
        shutil.move(f"{out}/{dst}", f"{out}/objects/{d}.{e['ext']}")
        shutil.move(f"{out}/receipts/{o}.receipt.json", f"{out}/receipts/{d}.receipt.json")
        dst = f"objects/{d}.{e['ext']}"
        pin = d
    manifest_objs.append({"module": e["module"], "file": dst, "sha256": pin,
                          "receipt": f"receipts/{pin}.receipt.json",
                          "symbols": sorted(set(e["symbols"])), "launcher": e["launcher"]})
if not any(SI in m["symbols"] for m in manifest_objs):
    report.append(f"STAND-IN SYMBOL {SI} is not in any proven object")
manifest = {"arch": "gfx1151", "objects": manifest_objs, "census_status": census_status,
            "standin": {"symbol": SI, "rows_per_block": 2, "block": [32, 1, 1], "k": 2304}}
json.dump(manifest, open(f"{out}/manifest.json", "w"), indent=1)
for ctx in (128, 2048):
    for src, dst in ((f"{j1}/ledger/ledger-frozen-ctx{ctx}.jsonl", f"ledger-frozen-ctx{ctx}.jsonl"),
                     (f"{j1}/ledger/ledger-meta-ctx{ctx}.json", f"ledger-meta-ctx{ctx}.json"),
                     (f"{j1}/ledger/arena-ctx{ctx}.bin", f"arena-ctx{ctx}.bin")):
        if os.path.exists(src):
            shutil.copy2(src, f"{out}/{dst}")
open(f"{out}/bundle-report.txt", "w").write("\n".join(report) + "\n")
print("\n".join(report))
print(len(manifest_objs), "objects in the manifest")
