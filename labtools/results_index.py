#!/usr/bin/env python3
r"""One queryable index of every measured number this project has written to a
JSON file.

The project has twice mis-attributed data provenance: once by writing a local
Metropolis+overrelaxation reference under the key ``wolff_ref``
(``fix_l128_reference.py:93``), and once by comparing k-hat values computed with
two different tail rules as if they were the same statistic.  Both are the same
class of bug -- a number travelling without its provenance.  This script is the
structural fix: it walks the known result directories, parses every JSON, and
emits one tidy row per measured quantity, carrying where it came from, how its
error was estimated, and how many samples are behind it.

Read-only.  It writes only into ``labtools/index/``.

Usage
-----
    python results_index.py --build
    python results_index.py --where L=128 --where kind=reference
    python results_index.py --where observable=chi --where L=96 --sort value
    python results_index.py --conflicts
    python results_index.py --where source~eta_channels --columns \
        source,L,observable,value,error

``--where`` accepts ``key=value`` (exact, case-insensitive),
``key~substring``, ``key!=value``, and numeric ``key>x`` / ``key<x``.  Repeating
``--where`` ANDs the conditions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
XY = os.path.dirname(HERE)
OUTDIR = os.path.join(HERE, "index")
CSV_PATH = os.path.join(OUTDIR, "results_index.csv")
JSON_PATH = os.path.join(OUTDIR, "results_index.json")
CONFLICT_PATH = os.path.join(OUTDIR, "provenance_conflicts.json")

PORTABLE = r"C:\Users\mxq\Desktop\eft\output\transfer\xy_snf_portable_20260811_v1"
TRANSFER = r"C:\Users\mxq\Desktop\eft\output\transfer"

MAX_JSON_BYTES = 40 * 1024 * 1024


def default_roots():
    """(path, recursive) pairs.  Missing paths are skipped silently."""
    roots = [
        (r"E:\xy_snf_refs_20260812", False),
        (XY, False),                                   # loose production JSONs
        (os.path.join(XY, "configs_eta_v2"), False),
        (os.path.join(XY, "configs_eta_equaless_20260728"), False),
        (os.path.join(XY, "sector_analysis", "out"), True),
        (os.path.join(XY, "sun_demo", "out"), True),
        (os.path.join(XY, "reports"), True),
        (os.path.join(XY, "crit112_multiseed_20260731"), True),
        (os.path.join(XY, "crit112_multiseed_20260802"), True),
        (os.path.join(XY, "o2_apt_pilot_20260802"), True),
        (os.path.join(XY, "staging_next_experiments"), True),
        (os.path.join(PORTABLE, "data"), True),
        (os.path.join(PORTABLE, "provenance"), True),
        (os.path.join(TRANSFER, "reanalysis_20260813"), True),
        (os.path.join(TRANSFER, "rebuild_20260813"), True),
    ]
    for d in sorted(os.listdir(XY)) if os.path.isdir(XY) else []:
        if d.startswith("analysis_"):
            roots.append((os.path.join(XY, d), True))
    for sub in ("su2", "su3"):
        base = os.path.join(XY, sub)
        if os.path.isdir(base):
            for d in sorted(os.listdir(base)):
                if d.startswith("out"):
                    roots.append((os.path.join(base, d), True))
    return roots


# --------------------------------------------------------------------------- #
# what counts as a measured quantity
# --------------------------------------------------------------------------- #
ERR_SUFFIXES = ("_err", "_error", "_se", "_std", "_sigma", "_uncertainty")

#  base key -> the sibling keys that may carry its error, in priority order
def error_candidates(k):
    return [k + s for s in ("_err", "_err_jk", "_err_boot", "_err_stat",
                            "_err_cov", "_error", "_se", "_std", "_sigma")] \
        + ["d" + k, "err_" + k, "sigma_" + k]


# quantities worth a row even when no error is stored next to them
STANDALONE = {
    "ESS_frac", "ESS_abs", "ess_frac", "ess_abs", "ess_fraction",
    "khat", "khat_std", "khat_standard", "khat_fixed20", "khat_20pct",
    "k_zhang_stephens", "k_scipy_mle",
    "W_var", "W_mean", "max_weight", "top1pct_mass", "top10_mass",
    "top100_mass", "top_1pct_mass", "top_0p1pct_mass",
    "tau", "tau_int", "tau_int_in_gaps", "snf_acc", "acc",
    "dF", "dF_hat", "entropy_ESS_frac", "chi2_dof", "KN_ratio",
    "Upsilon_inf", "eta_sw_L", "eta_ratio", "eta_grsw", "upsilon",
    "xi", "xi_2nd", "xi_second", "R_max", "delta_max",
}

# never emit these as observables -- they are configuration, not measurement
METADATA_KEYS = {
    "L", "beta", "beta0", "beta_tar", "beta_target", "gap", "n_step", "n_or",
    "batch", "pool", "n_meas", "n_boot", "n_save", "k_sweep", "seed", "chains",
    "n_chains", "n_therm", "N", "N_samples", "N_used", "n_blocks", "n_files",
    "block_size", "n_tail", "M_tail", "M_std", "M_20pct", "window",
    "format_version", "smearing_steps", "eras", "epochs", "n_seg", "seg_N",
    "size_bytes", "bytes", "mtime_ns", "elapsed_s", "wall_s", "train_time_s",
    "t_thermalize_s", "t_measure_s", "rss_bytes_at_write", "dof", "n_pts",
    "block_batches", "n_effective_chains", "nb_batches", "blocks",
    "peak_host_ram_mib", "peak_vram_alloc_mib", "peak_vram_reserved_mib",
    "refresh_sweeps", "lr", "lr_min_frac", "clip", "target_ess", "max_chunk",
    "min_free_gb", "rho_max", "n_batches", "n_pass", "n_jackknife_blocks",
    "created_at", "updated_at", "n_wind_nz", "eval_n_meas", "ti_therm",
    "ti_meas", "pre_B", "n_iter", "n_bins",
}

CTX_KEYS = {
    "L": "L", "beta": "beta", "beta_tar": "beta", "beta_target": "beta",
    "gap": "gap", "kernel": "kernel", "reference_kernel": "kernel",
    "algo": "kernel", "group": "group", "method": "method",
    "N_samples": "n_samples", "N": "n_samples", "n_step": "n_step",
    "ckpt": "ckpt", "checkpoint": "ckpt", "stem": "stem", "src": "src",
    "label": "label", "chains": "n_chains", "n_chains": "n_chains",
    "n_meas": "n_meas", "seed": "seed",
}

CELL_RE = re.compile(r"^bt(?P<bt>[0-9.]+)_g(?P<g>[0-9.]+)$")
REF_STEM_RE = re.compile(r"^ref_(?P<kernel>[a-z0-9]+)_L(?P<L>\d+)_b(?P<beta>[0-9.]+)"
                         r"(?P<tag>_.*)?$")
L_IN_NAME_RE = re.compile(r"(?:^|[_/\\])L(\d+)(?:[_./\\]|$)")
B_IN_NAME_RE = re.compile(r"(?:^|[_])b(?:eta)?(\d\.\d+)")

# node keys that declare what the numbers under them are
NODE_KIND = {
    "SNF": ("SNF", "snf"), "snf": ("SNF", "snf"), "O2": ("SNF", "snf-o2"),
    "snf_imh": ("SNF", "snf-imh"), "snf_L96": ("SNF", "snf"),
    "NE": ("NE", "ne"), "ne": ("NE", "ne"),
    "wolff_ref": ("reference", None), "reference": ("reference", None),
    "ref": ("reference", None),
    "local": ("reference", "localor"), "localor": ("reference", "localor"),
    "wolff": ("reference", "wolff"),
}

# error-method declared by the containing key
ERRNODE_METHOD = {
    "err_chain_jackknife": "chain_jackknife",
    "err_chain_bootstrap": "chain_bootstrap",
    "err_iid_delta": "iid_delta",
    "err_iid_bootstrap": "iid_bootstrap_flattened",
}

# fallback error method, keyed by a regex on the producing file name.  These are
# read off the producing script, not guessed; see INVENTORY.md.
PRODUCER_METHOD = [
    (r"^ref_.*\.json$", "see error_method column"),
    (r"^eval_physics.*\.json$", "iid_bootstrap_flattened(eval_physics.py:86)"),
    (r"^physics_L\d+_bt.*\.json$", "iid_bootstrap_flattened(eval_physics.py:86)"),
    (r"^_reval_.*\.json$", "iid_bootstrap_flattened(eval_physics.py:86)"),
    (r"^eta_channels.*\.json$", "superblock_jackknife_NB64(eta_channels.py:126)"),
    (r"^eta_refit_v2\.json$", "block_jackknife(eta_refit_v2.py:75)"),
    (r"^error_vs_n_.*\.json$", "block_bootstrap_128(build_error_vs_n_20260802.py)"),
    (r"^equaless_results\.json$",
     "block_jackknife(xy_equaless_postprocess.py:208)"),
    (r"^weight_tail_prefix_audit.*\.json$",
     "block_bootstrap_128(audit_xy_weight_tail_prefix.py:77)"),
    (r"^stage\d+_.*\.json$", "block_jackknife(reanalysis_varw_khat_20260813.py)"),
    (r"^snf_chi_highstat.*\.json$", "multinomial_bootstrap(snf_chi_highstat.py:89)"),
    (r"^closure_reanalysis\.json$",
     "block_jackknife(closure_reanalysis.py)"),
    (r"^results_(u1|su2|su3)_.*\.json$",
     "lane_bootstrap/jackknife_lanes(train_sun_demo.py:170,182)"),
    (r"^matrix_.*\.json$", "none_stored"),
    (r"^receptive_field_scaling\.json$",
     "moving_block_bootstrap(receptive_field_scaling.py:247)"),
]


def producer_method(fname):
    for pat, m in PRODUCER_METHOD:
        if re.match(pat, fname):
            return m
    return "unspecified"


# --------------------------------------------------------------------------- #
# walking
# --------------------------------------------------------------------------- #
def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(float(v)) else None
    return None


def _is_err_key(k):
    return (any(k.endswith(s) for s in ERR_SUFFIXES)
            or k.startswith("err_") or k.startswith("sigma_")
            or k in ("dtau", "q16", "q84", "q2p5", "q97p5", "q50"))


def classify_file(path):
    """(kind, kernel, L, beta, tag) inferred from the file's location + name."""
    fname = os.path.basename(path)
    stem = fname[:-5] if fname.endswith(".json") else fname
    low = path.lower()
    kind = kernel = None
    L = beta = None
    tag = ""

    m = REF_STEM_RE.match(stem)
    if m:
        kind, kernel = "reference", m.group("kernel")
        L, beta = int(m.group("L")), float(m.group("beta"))
        tag = (m.group("tag") or "").lstrip("_")
    if kind is None:
        if ("smoke" in low or "selftest" in low or low.endswith("_test.json")
                or stem.startswith("_check") or stem.startswith("_smoke")):
            kind = "test"
        elif re.search(r"[\\/](su2|su3|sun_demo)[\\/]", low):
            kind = "sun"
        elif re.search(r"[\\/](analysis_|reanalysis_|rebuild_)", low):
            kind = "analysis"
        elif re.match(r"(eval_physics|physics_L|_reval_)", stem):
            kind = "production_eval"
        elif re.match(r"(matrix_|span_|sweep_|compare_|train_|ablation_"
                      r"|crooks_|bench_|rho_|smearing_|their_mc)", stem):
            kind = "scan"
        elif re.match(r"(tau_int|autocorr|uwerr|diag_)", stem):
            kind = "autocorr"
        elif re.match(r"(eta_|precise_eta|snf_chi|receptive_field|sector_)", stem):
            kind = "analysis"
        elif re.match(r"(summary_L|manifest)", stem):
            kind = "ensemble_manifest"
        elif "queue" in stem or "provenance" in stem:
            kind = "provenance"
    if L is None:
        mm = L_IN_NAME_RE.search(stem)
        if mm:
            L = int(mm.group(1))
    if beta is None:
        mm = B_IN_NAME_RE.search(stem)
        if mm:
            beta = float(mm.group(1))
    return kind, kernel, L, beta, tag


def walk_json(node, path, ctx, rows, meta):
    """Depth-first; `ctx` is inherited and extended, never mutated in place."""
    if isinstance(node, list):
        for i, v in enumerate(node):
            if isinstance(v, (dict, list)):
                walk_json(v, path + [str(i)], ctx, rows, meta)
        return
    if not isinstance(node, dict):
        return

    local = dict(ctx)
    for k, v in node.items():
        if k in CTX_KEYS and isinstance(v, (int, float, str)) \
                and not isinstance(v, bool):
            local[CTX_KEYS[k]] = v

    # ref_chain_aware layout: central + several err_* dicts
    if isinstance(node.get("central"), dict):
        cen = node["central"]
        for ekey, emethod in ERRNODE_METHOD.items():
            ed = node.get(ekey)
            if not isinstance(ed, dict):
                continue
            for obs, val in cen.items():
                fv, ev = _num(val), _num(ed.get(obs))
                if fv is None:
                    continue
                rows.append(make_row(meta, local, path + [ekey], obs, fv, ev,
                                     emethod))
        for obs, val in cen.items():
            fv = _num(val)
            if fv is not None and not any(
                    isinstance(node.get(e), dict) for e in ERRNODE_METHOD):
                rows.append(make_row(meta, local, path + ["central"], obs, fv,
                                     None, "none_stored"))

    # ref_chain_aware tau_int layout
    if isinstance(node.get("tau_int"), dict):
        for obs, d in node["tau_int"].items():
            if isinstance(d, dict) and "tau_int_in_gaps" in d:
                rows.append(make_row(meta, local, path + ["tau_int"],
                                     "tau_int[%s]" % obs,
                                     _num(d["tau_int_in_gaps"]), None,
                                     "gamma_method(ref_chain_aware.py:171)"))

    # inside an err_* block every scalar is an error bar, not an observable;
    # they were already emitted above alongside their central values
    in_err_block = bool(path) and path[-1] in ERRNODE_METHOD

    consumed = set()
    for k, v in node.items():
        fv = _num(v)
        if (fv is None or in_err_block or k in METADATA_KEYS
                or _is_err_key(k) or k in consumed):
            continue
        ekey = next((c for c in error_candidates(k) if _num(node.get(c)) is not None),
                    None)
        if ekey is None and k not in STANDALONE:
            continue
        ev = _num(node.get(ekey)) if ekey else None
        method = None
        for pk in reversed(path):
            if pk in ERRNODE_METHOD:
                method = ERRNODE_METHOD[pk]
                break
        if method is None and ekey:
            if ekey.endswith("_err_jk"):
                method = "jackknife(unit unspecified in file)"
            elif ekey.endswith("_err_boot"):
                method = "bootstrap(unit unspecified in file)"
            elif ekey.endswith("_se"):
                method = "standard_error(as stored)"
        rows.append(make_row(meta, local, path, k, fv, ev,
                             method or meta["producer_method"]))
        if ekey:
            consumed.add(ekey)

    for k, v in node.items():
        if not isinstance(v, (dict, list)):
            continue
        sub = dict(local)
        cm = CELL_RE.match(k)
        if cm:
            sub["beta"] = float(cm.group("bt"))
            sub["gap"] = float(cm.group("g"))
        if k in NODE_KIND:
            kd, kn = NODE_KIND[k]
            sub["kind"] = kd
            if kn:
                sub["kernel"] = kn
        if re.fullmatch(r"\d{1,4}", k) and path and path[-1] in (
                "per_L", "volumes", "data", "rows", "per_volume", "cells") \
                or (re.fullmatch(r"\d{1,4}", k) and not path):
            sub["L"] = int(k)
        # beta-scan dictionaries key their entries by the beta value itself
        if re.fullmatch(r"\d\.\d+", k):
            sub["beta"] = round(float(k), 6)
        if path and path[-1] in ("streams", "records") and isinstance(v, dict):
            sub["stream"] = k
        walk_json(v, path + [k], sub, rows, meta)


def make_row(meta, ctx, path, obs, value, error, method):
    khat = ctx.get("khat")
    return {
        "source": meta["rel"],
        "source_abs": meta["abs"],
        "mtime": meta["mtime"],
        "kind": ctx.get("kind") or meta["kind"] or "unknown",
        "kernel": ctx.get("kernel") or meta["kernel"] or "",
        "L": ctx.get("L", meta["L"]) if ctx.get("L", meta["L"]) is not None else "",
        "beta": ctx.get("beta", meta["beta"]) if ctx.get("beta", meta["beta"]) is not None else "",
        "gap": ctx.get("gap", ""),
        "stream": ctx.get("stream", "") or ctx.get("label", "") or meta["tag"],
        "observable": obs,
        "value": value,
        "error": "" if error is None else error,
        "error_method": method,
        "n_samples": ctx.get("n_samples", ""),
        "khat": "" if khat is None else khat,
        "ckpt": ctx.get("ckpt", ""),
        "json_path": "/".join(path) if path else "",
    }


FIELDS = ["source", "kind", "kernel", "L", "beta", "gap", "stream",
          "observable", "value", "error", "error_method", "n_samples",
          "khat", "ckpt", "json_path", "mtime", "source_abs"]


def build(roots=None, verbose=True):
    roots = roots or default_roots()
    rows = []
    files = []
    seen = set()
    for root, recursive in roots:
        if not os.path.isdir(root):
            continue
        if recursive:
            for dp, dn, fn in os.walk(root):
                dn[:] = [d for d in dn if d not in ("__pycache__", ".git")]
                for f in fn:
                    if f.endswith(".json"):
                        files.append(os.path.join(dp, f))
        else:
            for f in sorted(os.listdir(root)):
                p = os.path.join(root, f)
                if f.endswith(".json") and os.path.isfile(p):
                    files.append(p)

    bad = []
    for p in files:
        key = os.path.normcase(os.path.abspath(p))
        if key in seen:
            continue
        seen.add(key)
        try:
            if os.path.getsize(p) > MAX_JSON_BYTES:
                bad.append((p, "skipped: > %d bytes" % MAX_JSON_BYTES))
                continue
            with open(p, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
        except Exception as e:
            bad.append((p, repr(e)))
            continue
        kind, kernel, L, beta, tag = classify_file(p)
        fname = os.path.basename(p)
        try:
            rel = os.path.relpath(p, XY)
        except ValueError:
            rel = p
        meta = {"abs": p, "rel": rel, "mtime": os.path.getmtime(p),
                "kind": kind, "kernel": kernel, "L": L, "beta": beta,
                "tag": tag, "producer_method": producer_method(fname)}
        n0 = len(rows)
        walk_json(data, [], {}, rows, meta)
        if verbose and len(rows) > n0:
            print("  %5d  %s" % (len(rows) - n0, rel), flush=True)

    for r in rows:
        r["mtime_iso"] = _iso(r["mtime"])
    os.makedirs(OUTDIR, exist_ok=True)
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS + ["mtime_iso"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump({"n_rows": len(rows), "n_files": len(seen),
                   "unreadable": bad, "fields": FIELDS + ["mtime_iso"],
                   "rows": rows}, f, indent=1)
    print("\nfiles parsed : %d" % len(seen))
    print("rows         : %d" % len(rows))
    if bad:
        print("unreadable   : %d" % len(bad))
        for p, e in bad[:10]:
            print("   %s  %s" % (p, e))
    print("wrote %s\n      %s" % (CSV_PATH, JSON_PATH))
    return rows


def _iso(ts):
    import datetime
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


# --------------------------------------------------------------------------- #
# provenance conflicts
# --------------------------------------------------------------------------- #
CORE_OBS = {"energy", "mag", "chi", "cv", "vortex", "upsilon"}
KHAT_OBS = {"khat", "khat_std", "khat_standard", "khat_fixed20", "khat_20pct"}
# Scans and training sweeps legitimately disagree at the same (L, beta): they
# are different protocols, not competing measurements of one number.  Only the
# layers that are supposed to be measuring the same physics are compared.
CONFLICT_KINDS = {"reference", "production_eval", "SNF", "NE", "analysis",
                  "ensemble_manifest"}


def conflicts(rows, nsigma=3.0):
    """Same (kind, L, beta, gap, observable) measured in more than one file with
    values that do not overlap.  These are the provenance questions to answer
    before quoting any of them."""
    groups = defaultdict(list)
    for r in rows:
        if r["L"] == "" or r["value"] == "":
            continue
        if r["observable"] in KHAT_OBS:
            # beta is not stored in every k-hat file; group by volume alone,
            # since every k-hat in this project is at beta = 1.12
            groups[("khat", r["L"], "", "", "khat[any tail rule]")].append(r)
            continue
        if r["beta"] == "":
            continue
        if r["observable"] not in CORE_OBS or r["kind"] not in CONFLICT_KINDS:
            continue
        # `gap` means two different things in this project: the annealing
        # interval beta_target - beta_0 in the SNF/NE cells, and the number of
        # updates between measurements in the reference NPZ/JSON pairs.  It
        # separates genuinely different SNF experiments, but two references at
        # the same (L, beta) must agree whatever their measurement gap is.
        gap = "" if r["kind"] == "reference" else r["gap"]
        key = (r["kind"], r["L"], r["beta"], gap, r["observable"])
        groups[key].append(r)

    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        # one entry per (file, json location); a file that stores the same
        # number under several error methods is not a conflict with itself
        best = {}
        for r in rs:
            best.setdefault((r["source"], r["json_path"].rsplit("/", 1)[0],
                             r["observable"], r["value"]), r)
        rs = list(best.values())
        srcs = {r["source"] for r in rs}
        if len(srcs) < 2:
            continue
        vals = [r["value"] for r in rs]
        lo, hi = min(vals), max(vals)
        if hi == lo:
            continue
        rel = abs(hi - lo) / max(abs(hi), abs(lo), 1e-300)
        errs = [r["error"] for r in rs if r["error"] != ""]
        emax = max(errs) if errs else 0.0
        z = abs(hi - lo) / (emax * math.sqrt(2)) if emax > 0 else float("inf")
        if z < nsigma and rel < 0.02:
            continue
        out.append({
            "kind": key[0], "L": key[1], "beta": key[2], "gap": key[3],
            "observable": key[4], "n_rows": len(rs), "n_sources": len(srcs),
            "min": lo, "max": hi, "rel_spread": rel,
            "z_if_largest_error_believed": z,
            "entries": sorted(
                [{"source": r["source"], "json_path": r["json_path"],
                  "observable": r["observable"],
                  "kernel": r["kernel"], "stream": r["stream"],
                  "value": r["value"], "error": r["error"],
                  "error_method": r["error_method"],
                  "n_samples": r["n_samples"]} for r in rs],
                key=lambda d: d["value"]),
        })
    out.sort(key=lambda d: -(d["z_if_largest_error_believed"]
                             if math.isfinite(d["z_if_largest_error_believed"])
                             else 1e9 + d["rel_spread"]))
    return out


# --------------------------------------------------------------------------- #
# query CLI
# --------------------------------------------------------------------------- #
COND = re.compile(r"^(?P<k>[A-Za-z_]+)\s*(?P<op>!=|>=|<=|~|=|>|<)\s*(?P<v>.*)$")


def match(row, conds):
    for k, op, v in conds:
        if k not in row:
            return False
        cell = row[k]
        s = "" if cell == "" else str(cell)
        if op == "~":
            if v.lower() not in s.lower():
                return False
        elif op in ("=", "!="):
            try:
                eq = (float(s) == float(v))
            except (TypeError, ValueError):
                eq = (s.lower() == v.lower())
            if (op == "=") != eq:
                return False
        else:
            try:
                x, y = float(s), float(v)
            except (TypeError, ValueError):
                return False
            if op == ">" and not x > y:
                return False
            if op == "<" and not x < y:
                return False
            if op == ">=" and not x >= y:
                return False
            if op == "<=" and not x <= y:
                return False
    return True


def load_rows():
    if not os.path.exists(JSON_PATH):
        sys.exit("no index yet; run:  python results_index.py --build")
    with open(JSON_PATH, encoding="utf-8") as f:
        return json.load(f)["rows"]


def fmt_table(rows, columns, limit):
    cols = columns or ["source", "kind", "kernel", "L", "beta", "observable",
                       "value", "error", "error_method", "n_samples", "khat"]
    shown = rows[:limit] if limit else rows
    w = {c: max(len(c), *(len(_cell(r, c)) for r in shown)) if shown else len(c)
         for c in cols}
    w = {c: min(v, 52) for c, v in w.items()}
    lines = ["  ".join(c.ljust(w[c])[:w[c]] for c in cols),
             "  ".join("-" * w[c] for c in cols)]
    for r in shown:
        lines.append("  ".join(_cell(r, c).ljust(w[c])[:w[c]] for c in cols))
    if limit and len(rows) > limit:
        lines.append("... %d more rows" % (len(rows) - limit))
    return "\n".join(lines)


def _cell(r, c):
    v = r.get(c, "")
    if isinstance(v, float):
        return "%.6g" % v
    return str(v)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true", help="rebuild the index")
    ap.add_argument("--where", action="append", default=[],
                    metavar="K=V", help="filter, repeatable; also K~sub, K>x")
    ap.add_argument("--columns", default=None, help="comma-separated columns")
    ap.add_argument("--sort", default=None, help="column to sort by")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--all", action="store_true", help="no row limit")
    ap.add_argument("--conflicts", action="store_true",
                    help="report values that disagree across sources")
    ap.add_argument("--nsigma", type=float, default=3.0)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args(argv)

    if args.build:
        rows = build()
    else:
        rows = load_rows()

    if args.conflicts or args.build:
        cf = conflicts(rows, args.nsigma)
        os.makedirs(OUTDIR, exist_ok=True)
        with open(CONFLICT_PATH, "w", encoding="utf-8") as f:
            json.dump({"n": len(cf), "nsigma": args.nsigma, "conflicts": cf},
                      f, indent=1)
        print("provenance conflicts: %d  (-> %s)" % (len(cf), CONFLICT_PATH))
        if args.conflicts:
            for c in cf[: (None if args.all else 25)]:
                print("\n%s L=%s beta=%s gap=%s  %s   spread %.3g "
                      "(%.2f%%)  z=%.1f"
                      % (c["kind"], c["L"], c["beta"], c["gap"],
                         c["observable"], c["max"] - c["min"],
                         100 * c["rel_spread"],
                         c["z_if_largest_error_believed"]))
                for e in c["entries"]:
                    print("    %-16s %-14.6g +/- %-11s N=%-9s %-30s %s :: %s"
                          % (e["observable"][:16], e["value"],
                             _cell(e, "error"), e["n_samples"],
                             e["error_method"][:30], e["source"],
                             e["json_path"]))
            return 0

    if args.summary or args.build:
        by = defaultdict(int)
        for r in rows:
            by[r["kind"]] += 1
        print("\nrows by kind: " + ", ".join("%s=%d" % kv
                                             for kv in sorted(by.items())))
        obs = defaultdict(int)
        for r in rows:
            obs[r["observable"]] += 1
        top = sorted(obs.items(), key=lambda kv: -kv[1])[:18]
        print("top observables: " + ", ".join("%s=%d" % kv for kv in top))
        if args.build:
            return 0

    conds = []
    for w in args.where:
        m = COND.match(w)
        if not m:
            sys.exit("cannot parse --where %r" % w)
        conds.append((m.group("k"), m.group("op"), m.group("v")))
    sel = [r for r in rows if match(r, conds)]
    if args.sort:
        sel.sort(key=lambda r: (r.get(args.sort) == "",
                                _sortkey(r.get(args.sort, ""))))
    cols = args.columns.split(",") if args.columns else None
    print(fmt_table(sel, cols, None if args.all else args.limit))
    print("\n%d rows" % len(sel))
    return 0


def _sortkey(v):
    try:
        return (0, float(v))
    except (TypeError, ValueError):
        return (1, str(v))


if __name__ == "__main__":
    sys.exit(main())
