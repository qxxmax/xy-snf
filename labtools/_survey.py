#!/usr/bin/env python3
"""Read-only survey of the xy_snf tree: import graph, entry points, reference
scan against the manuscript and the loop ledger, and a duplication census.

Writes only into labtools/_survey_out/.  Touches nothing else.
"""
from __future__ import annotations

import ast
import json
import os
import re
import sys
from collections import defaultdict

ROOT = r"D:\thermohmcsnf2d\xy_snf"
PKG = r"C:\Users\mxq\Desktop\eft\output\transfer\xy_snf_portable_20260811_v1"
TRANSFER = r"C:\Users\mxq\Desktop\eft\output\transfer"
OUT = os.path.join(ROOT, "labtools", "_survey_out")

SKIP_DIRS = {"__pycache__", ".git", "labtools"}


def py_files(root):
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in SKIP_DIRS]
        for f in fn:
            if f.endswith(".py"):
                yield os.path.join(dp, f)


def rel(p, base=ROOT):
    try:
        return os.path.relpath(p, base)
    except ValueError:
        return p


def parse(path):
    try:
        src = open(path, "r", encoding="utf-8", errors="replace").read()
    except Exception as e:
        return None, str(e)
    try:
        return ast.parse(src), src
    except SyntaxError as e:
        return None, f"SyntaxError: {e}"


def analyse(path):
    tree, src = parse(path)
    rec = {
        "path": rel(path),
        "abs": path,
        "bytes": os.path.getsize(path),
        "mtime": os.path.getmtime(path),
        "imports": [],
        "defs": [],
        "classes": [],
        "has_main": False,
        "argparse": False,
        "error": None,
        "lines": 0,
    }
    if tree is None:
        rec["error"] = src
        return rec
    rec["lines"] = src.count("\n") + 1
    rec["has_main"] = "__main__" in src and "if __name__" in src
    rec["argparse"] = "argparse" in src or "ArgumentParser" in src
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                rec["imports"].append(a.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:
                mod = "." * node.level + mod
            rec["imports"].append(mod)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            rec["defs"].append({"name": node.name, "line": node.lineno})
        elif isinstance(node, ast.ClassDef):
            rec["classes"].append({"name": node.name, "line": node.lineno})
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    rec["defs"].append({"name": f"{node.name}.{sub.name}",
                                        "line": sub.lineno})
    return rec


# ---------------------------------------------------------------- duplication
PATTERNS = {
    "psis_khat": r"khat|k_hat|gpdfit|pareto|psis",
    "tau_int": r"tau_int|integrated_tau|autocorr|uwerr|auto_window|gamma_F",
    "jackknife": r"jackknife|jack_?knife|\bjk\b|delete.?one",
    "bootstrap": r"bootstrap|\bboot\b|resample",
    "drift": r"drift|thermaliz|equilibrat|first.half|second.half",
    "xi_second_moment": r"second.moment|xi_2nd|xi_second|correlation_length|\bxi\b",
    "ess": r"\bESS\b|ess_frac|ESS_frac|effective_sample",
    "energy_obs": r"def energy|energy_density|internal_energy|E_total|sum_cos",
    "helicity": r"upsilon|helicity|Upsilon",
    "beta_schedule": r"linspace\(.*beta|beta_schedule|betas\s*=|anneal|schedule",
    "logJ": r"logJ|log_?jac|logdet|ldj",
    "wolff": r"wolff|cluster_flip",
    "chi_susc": r"def chi|susceptib|beta \* V \*|beta\*V\*",
}


def census(records):
    hits = defaultdict(list)
    for r in records:
        try:
            src = open(r["abs"], "r", encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        lines = src.splitlines()
        for key, pat in PATTERNS.items():
            rx = re.compile(pat, re.I)
            ln = [i + 1 for i, L in enumerate(lines) if rx.search(L)]
            if ln:
                hits[key].append({"path": r["path"], "n": len(ln),
                                  "first_lines": ln[:12]})
    return {k: sorted(v, key=lambda d: -d["n"]) for k, v in hits.items()}


def scan_refs(text_paths, names):
    """Which of `names` appear literally in each text file."""
    out = {}
    for tp in text_paths:
        if not os.path.exists(tp):
            continue
        try:
            t = open(tp, "r", encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        found = {}
        for n in names:
            stem = os.path.basename(n)
            if stem and stem in t:
                idx = [m.start() for m in re.finditer(re.escape(stem), t)]
                found[stem] = len(idx)
        out[tp] = found
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    records = [analyse(p) for p in py_files(ROOT)]
    pkg_records = [analyse(p) for p in py_files(PKG)] if os.path.isdir(PKG) else []
    tr_records = []
    if os.path.isdir(TRANSFER):
        for f in os.listdir(TRANSFER):
            if f.endswith(".py"):
                tr_records.append(analyse(os.path.join(TRANSFER, f)))

    # module name -> record  (top-level scripts importable as bare names)
    by_mod = {}
    for r in records:
        p = r["path"].replace("\\", "/")
        if "/" not in p:
            by_mod[p[:-3]] = r
    local_pkgs = {"snf_xy", "su2", "su3", "their_mc", "theory", "diag_paired"}

    edges = []
    for r in records:
        for imp in r["imports"]:
            top = imp.split(".")[0]
            if top in by_mod or top in local_pkgs:
                edges.append({"from": r["path"], "to": imp})

    consumers = defaultdict(set)
    for e in edges:
        consumers[e["to"]].add(e["from"])

    snf_mods = sorted(x["path"] for x in records
                      if x["path"].replace("\\", "/").startswith("snf_xy/"))
    snf_consumers = {}
    for m in snf_mods:
        name = "snf_xy." + os.path.basename(m)[:-3]
        c = sorted(consumers.get(name, set()))
        # also `from snf_xy import X`
        snf_consumers[name] = c

    entry = [r["path"] for r in records if r["has_main"]]

    names = [r["path"] for r in records]
    texts = [
        os.path.join(PKG, "main.tex"),
        os.path.join(ROOT, "theory", "LOOP_LEDGER.md"),
        os.path.join(TRANSFER, "DATA_ANOMALY_AUDIT_20260812.md"),
        os.path.join(TRANSFER, "REBUILD_REPORT_20260813.md"),
        os.path.join(TRANSFER, "AUDIT_RESOLUTION_20260812.md"),
        os.path.join(PKG, "PACKAGE_MANIFEST.csv"),
        os.path.join(PKG, "EXTERNAL_INPUTS.csv"),
    ]
    refs = scan_refs(texts, names)

    result = {
        "n_py_root": len(records),
        "n_py_pkg": len(pkg_records),
        "n_py_transfer": len(tr_records),
        "records": records,
        "pkg_records": pkg_records,
        "transfer_records": tr_records,
        "edges": edges,
        "snf_consumers": snf_consumers,
        "entry_points": entry,
        "refs": refs,
        "census": census(records + pkg_records + tr_records),
    }
    with open(os.path.join(OUT, "survey.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, default=str)
    print("py under ROOT:", len(records))
    print("py under PKG :", len(pkg_records))
    print("py in transfer:", len(tr_records))
    print("import edges (local):", len(edges))
    print("entry points:", len(entry))
    print("wrote", os.path.join(OUT, "survey.json"))


if __name__ == "__main__":
    sys.exit(main())
