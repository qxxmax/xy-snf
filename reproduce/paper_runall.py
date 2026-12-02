"""One-run reconstruction of published XY-SNF tables and figures.

Reads archived JSON/TeX only. Does not retrain, does not write the portable
package, does not import snf_xy. Called from reproduce_xy_snf_paper_runall.ipynb.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import traceback
from pathlib import Path

REPORT: list[dict] = []
PATHS: dict = {}
AVAIL: dict = {}
DATA: dict = {}


def _xy_snf_root() -> Path:
    starts = []
    g = globals()
    for key in ("__vsc_ipynb_file__", "__session__"):
        nb = g.get(key)
        if nb:
            starts.append(Path(str(nb)).resolve().parent)
            break
    starts.append(Path.cwd().resolve())
    here = Path(__file__).resolve().parent
    starts.insert(0, here)
    seen = set()
    for start in starts:
        cur = start
        while True:
            if cur in seen:
                break
            seen.add(cur)
            if (cur / "snf_xy").is_dir() and (cur / "matrix_o2.py").is_file():
                return cur
            if cur.name == "reproduce" and (cur.parent / "snf_xy").is_dir():
                return cur.parent
            if cur.parent == cur:
                break
            cur = cur.parent
    fallback = Path(r"D:\thermohmcsnf2d\xy_snf")
    if (fallback / "snf_xy").is_dir():
        return fallback
    raise FileNotFoundError("cannot find xy_snf (need snf_xy/ and matrix_o2.py)")


def record(tag: str, status: str, detail: str = "", hard: bool = False) -> None:
    REPORT.append({"tag": tag, "status": status, "detail": detail, "hard": hard})
    mark = "HARD " if hard else ""
    print(f"[{mark}{status}] {tag}" + (f"  {detail}" if detail else ""))


def check_num(tag: str, got: float, ref: float, dec: int, hard: bool = True) -> bool:
    tol = 0.6 * 10 ** (-dec)
    ok = abs(float(got) - float(ref)) <= tol
    record(tag, "PASS" if ok else "FAIL", f"{got} vs {ref} (dec={dec})", hard=hard)
    return ok


def check_str(tag: str, got: str, ref: str, hard: bool = True) -> bool:
    ok = str(got) == str(ref)
    record(tag, "PASS" if ok else "FAIL", f"{got!r} vs {ref!r}", hard=hard)
    return ok


def texnum(s: str):
    s = str(s).strip().strip("$")
    s = s.replace(r"\,", "").replace(r"^{\dagger}", "").replace(r"$^{\dagger}$", "")
    s = s.replace("†", "").replace(r"\dagger", "")
    m = re.match(r"^([-+]?\d+(?:\.\d+)?)(?:\((\d+)\))?$", s)
    if not m:
        return None
    v = float(m.group(1))
    if m.group(2) is None:
        return v, None, 0
    dec = len(m.group(1).split(".")[1]) if "." in m.group(1) else 0
    return v, int(m.group(2)) * 10.0 ** (-dec), dec


def setup(vsc_ipynb_file=None) -> dict:
    REPORT.clear()
    if vsc_ipynb_file:
        globals()["__vsc_ipynb_file__"] = vsc_ipynb_file
    xy = _xy_snf_root()
    pkg = Path(os.environ.get(
        "XY_SNF_PKG",
        r"C:\Users\mxq\Desktop\eft\output\transfer\xy_snf_portable_20260811_v1",
    ))
    paper = Path(os.environ.get("XY_SNF_PAPER", r"C:\Users\mxq\Desktop\xy_snf_prd"))
    rean = Path(os.environ.get(
        "XY_SNF_REAN",
        r"C:\Users\mxq\Desktop\eft\output\transfer\reanalysis_20260813",
    ))
    rebuild = Path(os.environ.get(
        "XY_SNF_REBUILD",
        r"C:\Users\mxq\Desktop\eft\output\transfer\rebuild_20260813",
    ))
    out = xy / "reproduce" / "out_paper_runall"
    stage = out / "stage"
    for d in (out / "tables", out / "figures", out / "reference", stage):
        d.mkdir(parents=True, exist_ok=True)
    PATHS.clear()
    PATHS.update(
        XY=xy, PKG=pkg, PAPER=paper, REAN=rean, REBUILD=rebuild,
        OUT=out, STAGE=stage, CLOSURE=xy / "analysis_submission_closure_20260809",
        MULTI=pkg / "data" / "analysis_multichannel_eta_20260730",
        UPS=pkg / "data" / "analysis_upsilon_ref_20260816",
    )
    print("cwd   ", Path.cwd())
    for k, v in PATHS.items():
        print(f"{k:<8} {v}  {'OK' if Path(v).exists() else 'MISSING'}")
    if not (pkg / "table_upsilon_ref.tex").is_file():
        raise FileNotFoundError(
            f"PKG looks like the wrong portable pack (no table_upsilon_ref.tex): {pkg}"
        )
    return PATHS


def preflight() -> dict:
    AVAIL.clear()
    needed = {
        "reanalysis": PATHS["REAN"] / "reanalysis_20260813.json",
        "eta_refit": PATHS["XY"] / "eta_refit_v2.json",
        "eval_L16": PATHS["XY"] / "eval_physics_L16.json",
        "eval_L32": PATHS["XY"] / "eval_physics_L32.json",
        "eval_L64": PATHS["XY"] / "eval_physics_L64.json",
        "eval_L128": PATHS["XY"] / "eval_physics_L128.json",
        "tau_int": PATHS["XY"] / "tau_int_chains.json",
        "ti_audit": PATHS["CLOSURE"] / "free_energy_ti_audit.json",
        "upsilon": PATHS["UPS"] / "upsilon_snf_vs_ref_20260813.json",
        "psis": PATHS["MULTI"] / "psis_tail_audit.json",
        "channel": PATHS["MULTI"] / "channel_robustness_current.json",
        "primary_no128": PATHS["MULTI"] / "primary_no128_bootstrap.json",
        "tail_v3": PATHS["MULTI"] / "weight_tail_prefix_audit_20260809_v3.json",
        "main_tex": PATHS["PAPER"] / "main.tex",
        "table_upsilon": PATHS["PKG"] / "table_upsilon_ref.tex",
        "table_varw": PATHS["PKG"] / "table_varw_scaling_20260813.tex",
        "table_perf": PATHS["PKG"] / "table_perf.tex",
        "table_eta_ch": PATHS["PKG"] / "table_eta_channels.tex",
        "crooks_audit": PATHS["CLOSURE"] / "crooks_bar_sign_audit.json",
        "pull_matrix": PATHS["REBUILD"] / "pull_matrix_20260813.json",
    }
    print(f"{'item':<18} {'status':<8} path")
    for k, p in needed.items():
        ok = Path(p).is_file()
        AVAIL[k] = ok
        print(f"{k:<18} {'OK' if ok else 'SKIP':<8} {p}")
        if not ok:
            record(f"preflight:{k}", "SKIP", str(p))
    # never open configs_eta
    ce = PATHS["XY"] / "configs_eta"
    AVAIL["configs_eta_dir"] = ce.is_dir()
    print("configs_eta dir exists =", ce.is_dir(), "(not opened)")
    return AVAIL


def _load(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_data() -> dict:
    DATA.clear()
    if AVAIL.get("reanalysis"):
        DATA["rean"] = _load(PATHS["REAN"] / "reanalysis_20260813.json")
    if AVAIL.get("eta_refit"):
        DATA["eta"] = _load(PATHS["XY"] / "eta_refit_v2.json")
    if AVAIL.get("upsilon"):
        DATA["ups"] = _load(PATHS["UPS"] / "upsilon_snf_vs_ref_20260813.json")
    if AVAIL.get("psis"):
        DATA["psis"] = _load(PATHS["MULTI"] / "psis_tail_audit.json")
    if AVAIL.get("channel"):
        DATA["ch"] = _load(PATHS["MULTI"] / "channel_robustness_current.json")
    if AVAIL.get("primary_no128"):
        DATA["p128"] = _load(PATHS["MULTI"] / "primary_no128_bootstrap.json")
    if AVAIL.get("ti_audit"):
        DATA["ti"] = _load(PATHS["CLOSURE"] / "free_energy_ti_audit.json")
    if AVAIL.get("crooks_audit"):
        DATA["crooks"] = _load(PATHS["CLOSURE"] / "crooks_bar_sign_audit.json")
    if AVAIL.get("tail_v3"):
        DATA["tail"] = _load(PATHS["MULTI"] / "weight_tail_prefix_audit_20260809_v3.json")
    if AVAIL.get("tau_int"):
        DATA["tau"] = _load(PATHS["XY"] / "tau_int_chains.json")
    if AVAIL.get("pull_matrix"):
        DATA["pull"] = _load(PATHS["REBUILD"] / "pull_matrix_20260813.json")
    DATA["eval"] = {}
    for L in (16, 32, 64, 128):
        key = f"eval_L{L}"
        if AVAIL.get(key):
            DATA["eval"][L] = _load(PATHS["XY"] / f"eval_physics_L{L}.json")
    if AVAIL.get("main_tex"):
        DATA["main_tex"] = Path(PATHS["PAPER"] / "main.tex").read_text(encoding="utf-8")
    return DATA


def assert_frozen() -> None:
    eta = DATA.get("eta", {}).get("data", {})
    want_ess = {16: 93321, 32: 72854, 48: 46259, 64: 20867, 96: 1892, 128: 414}
    for L, w in want_ess.items():
        d = eta.get(str(L))
        if not d:
            record(f"L3:ESS[{L}]", "SKIP", "eta_refit missing")
            continue
        check_num(f"L3:ESS[{L}]", int(round(d["ESS_abs"])), w, 0, hard=True)
    if "16" in eta:
        check_str("L3:ESS/N[16]", f"{eta['16']['ESS_abs'] / eta['16']['N']:.4f}", "0.9299")
    else:
        record("L3:ESS/N[16]", "SKIP", "eta_refit missing L=16")
    if "96" in eta:
        check_str("L3:ESS/N[96]", f"{eta['96']['ESS_abs'] / eta['96']['N']:.5f}", "0.03771")
    else:
        record("L3:ESS/N[96]", "SKIP", "eta_refit missing L=96")
    if "128" in eta:
        check_str("L3:ESS/N[128]", f"{eta['128']['ESS_abs'] / eta['128']['N']:.6f}", "0.004139")
    else:
        record("L3:ESS/N[128]", "SKIP", "eta_refit missing L=128")
    psis = DATA.get("psis", {}).get("records", {})
    rec16 = psis.get("16") or psis.get(16)
    if rec16:
        k = rec16["estimates"]["standard_psis_reff1"]["k_zhang_stephens"]
        check_str("L3:khat[16]", f"{k:.3f}", "0.013")
    else:
        record("L3:khat[16]", "SKIP", "psis missing L=16")
    rec128 = psis.get("128") or psis.get(128)
    if rec128:
        k128 = rec128["estimates"]["standard_psis_reff1"]["k_zhang_stephens"]
        check_str("L3:khat[128]", f"{k128:.3f}", "0.772")
        if k128 <= 0.5:
            record("L3:khat[128]>1/2", "FAIL", f"{k128} <= 0.5", hard=True)
        else:
            record("L3:khat[128]>1/2", "PASS", f"{k128} > 0.5", hard=True)
    else:
        record("L3:khat[128]", "SKIP", "psis missing L=128")
    vt = DATA.get("rean", {}).get("var_table", {}).get("snf", {})
    if "16" in vt:
        check_str("L3:varW[16]", f"{vt['16'][0]:.4f}", "0.0788")
    else:
        record("L3:varW[16]", "SKIP", "var_table missing L=16")
    if "128" in vt:
        check_str("L3:varW[128]", f"{vt['128'][0]:.3f}", "22.924")
    else:
        record("L3:varW[128]", "SKIP", "var_table missing L=128")
    fits = DATA.get("rean", {}).get("stage2_fits", {})
    if fits:
        ne = fits["ne"]["ols_all"]
        snf = fits["snf"]["ols_all"]
        check_str(
            "L3:alpha_NE",
            f"{ne['alpha']:.3f}({int(round(ne['alpha_err'] * 1000))})",
            "1.183(6)",
        )
        check_str(
            "L3:alpha_SNF",
            f"{snf['alpha']:.2f}({int(round(snf['alpha_err'] * 100))})",
            "1.38(2)",
        )
    else:
        record("L3:alpha_NE", "SKIP", "stage2_fits missing")
        record("L3:alpha_SNF", "SKIP", "stage2_fits missing")
    ti = DATA.get("ti")
    if ti:
        t = ti["thermodynamic_integration"]
        check_str("L3:dF_TI", f"{t['combined']:.4f}", "-36.0237")
        check_str("L3:dF_TI_err", f"{t['total_error']:.4f}", "0.0076")
        check_num("L3:TI.L", ti["L"], 16, 0)
        check_str("L3:TI.beta0", f"{ti['beta0']:.2f}", "1.02")
        check_str("L3:TI.beta1", f"{ti['beta1']:.2f}", "1.12")
        ne = ti["jarzynski"]["ne"]
        snf = ti["jarzynski"]["snf"]
        check_str("L3:dF_NE", f"{ne['estimate']:.4f}", "-36.0351")
        check_str("L3:dF_SNF", f"{snf['estimate']:.5f}", "-36.03829")
        z_ne = abs(ne["estimate"] - t["combined"]) / math.sqrt(
            t["total_error"] ** 2 + ne["bootstrap"]["sd"] ** 2
        )
        z_snf = abs(snf["estimate"] - t["combined"]) / math.sqrt(
            t["total_error"] ** 2 + snf["bootstrap"]["sd"] ** 2
        )
        check_str("L3:z_NE", f"{z_ne:.2f}", "1.46")
        check_str("L3:z_SNF", f"{z_snf:.2f}", "1.89")
        for x in (t["combined"], ne["estimate"], snf["estimate"]):
            if abs(x + 36.0237) >= 0.5:
                record("L3:guard_dF", "FAIL", f"non-production dF leaked: {x}", hard=True)
    else:
        record("L3:dF_TI", "SKIP", "ti_audit missing")
    crooks = DATA.get("crooks")
    if crooks:
        role = str(crooks.get("role", ""))
        ok = role.startswith("development")
        record("L3:crooks_role", "PASS" if ok else "FAIL", role, hard=True)
    else:
        record("L3:crooks_role", "SKIP", "crooks audit missing")
    wm = DATA.get("ch", {}).get("weber_minnhagen", {}).get("no128", {})
    if wm:
        check_str(
            "L3:eta_Upsilon",
            f"{wm['eta_sw']:.5f}({int(round(wm['eta_sw_err'] * 1e5))})",
            "0.25145(57)",
        )
    else:
        record("L3:eta_Upsilon", "SKIP", "weber_minnhagen.no128 missing")
    ev = DATA.get("eval", {}).get(16, {}).get("cells", {})
    if "bt1.000_g0.100" in ev:
        check_str("L3:perf.0.90to1.00", f"{ev['bt1.000_g0.100']['SNF']['ESS_frac']:.4f}", "0.8311")
    else:
        record("L3:perf.0.90to1.00", "SKIP", "eval L16 cell missing")
    if "bt1.120_g0.400" in ev:
        check_str("L3:perf.hard", f"{ev['bt1.120_g0.400']['SNF']['ESS_frac']:.4f}", "0.1290")
    else:
        record("L3:perf.hard", "SKIP", "eval L16 hard-corner missing")
    # high-stat N must not appear in screening eval
    bad = []
    for L, blob in DATA.get("eval", {}).items():
        for cell in blob.get("cells", {}).values():
            for meth in ("NE", "SNF"):
                n = cell.get(meth, {}).get("N_samples")
                if n in (100352, 50176, 100096):
                    bad.append((L, meth, n))
    record("L3:no_highstat_in_eval", "PASS" if not bad else "FAIL", str(bad), hard=True)
    lint_l128(DATA.get("main_tex", ""), tag="L3:main.tex_L128_wording")


def lint_l128(text: str, tag: str = "lint") -> None:
    if not str(text).strip():
        record(tag, "SKIP", "no main.tex")
        return
    banned = [
        "no ESS", "zero ESS", "ESS = 0", "ESS=0", "ESS is zero", "无 ESS", "没有 ESS",
        "infinite variance", "variance of the importance weights diverges",
        "mean importance weight is no longer defined",
    ]
    low = text.lower()
    hit = [b for b in banned if b.lower() in low]
    if hit:
        record(tag, "FAIL", f"banned phrasing {hit}", hard=True)
        return
    record(tag, "PASS", "no banned L=128 ESS phrasing")


def _copy_tex(name: str) -> Path | None:
    src = PATHS["PKG"] / name
    if not src.is_file():
        record(f"tex:{name}", "SKIP", "missing")
        return None
    dst = PATHS["OUT"] / "tables" / name
    shutil.copy2(src, dst)
    return dst


def tables() -> None:
    # L1: PKG table vs main.tex label body, skip backups
    labels = {
        "table_upsilon_ref.tex": "tab:upsilon-ref",
        "table_varw_scaling_20260813.tex": "tab:varw-scaling",
        "table_tau_int.tex": "tab:tauint",
        "table_eta_channels.tex": "tab:eta-channels",
        "table_stepcount.tex": "tab:stepcount",
        "table_perf.tex": "tab:perf",
        "table_physics_L16.tex": "tab:physics-L16",
        "table_physics_L32.tex": "tab:physics-L32",
        "table_physics_L64.tex": "tab:physics-L64",
        "table_physics_L128.tex": "tab:physics-L128",
        "table_weight_tail_prefix_20260809_v3.tex": "tab:weight-tail-prefix",
    }
    main = DATA.get("main_tex", "")
    for fname, lab in labels.items():
        p = _copy_tex(fname)
        if p is None or not main:
            continue
        body_pkg = _tabular_body(p.read_text(encoding="utf-8"))
        body_main = _tabular_body_from_label(main, lab)
        if body_main is None:
            record(f"L1:{lab}", "SKIP", "no tabular after label in main.tex")
            continue
        ok = _norm(body_pkg) == _norm(body_main)
        record(f"L1:{lab}", "PASS" if ok else "FAIL", fname, hard=False)

    # L2 samples from JSON
    if "ups" in DATA:
        rows = DATA["ups"]["rows"]
        print("\n--- tab:upsilon-ref from JSON ---")
        print(f"{'L':>4} {'SNF':>14} {'ref':>14} {'pull':>7}")
        for r in rows:
            print(f"{r['L']:4d} {r['snf']:.5f}({r['snf_err']:.5f}) {r['ref']:.5f} {r['pull']:+.2f}")
        r16 = next(x for x in rows if x["L"] == 16)
        check_num("L2:Upsilon_SNF[16]", r16["snf"], 0.64736, 5, hard=False)
    if "rean" in DATA:
        print("\n--- tab:varw-scaling from JSON ---")
        vt = DATA["rean"]["var_table"]
        for L in ("16", "32", "48", "64", "96", "128"):
            s, se = vt["snf"][L]
            n, ne = vt["ne"][L]
            ratio = n / s
            print(f"L={L:>3}  SNF {s:.4f}  NE {n:.4f}  NE/SNF {ratio:.3f}")
    ev = DATA.get("eval", {}).get(16, {}).get("cells", {})
    if ev:
        print("\n--- tab:perf L=16 screening (eval_physics) ---")
        print(f"{'cell':<18} {'NE':>8} {'SNF':>8}")
        for key in sorted(ev):
            ne, snf = ev[key]["NE"]["ESS_frac"], ev[key]["SNF"]["ESS_frac"]
            print(f"{key:<18} {ne:8.4f} {snf:8.4f}")
    if "p128" in DATA and "ch" in DATA:
        fr = DATA["p128"]["free"]
        print("\n--- tab:eta-channels sources (do not unify) ---")
        print(f"L<=96 free eta={fr['eta']:.4f}  cov_err={fr['eta_err_cov']:.4f}  chi2/dof={fr['chi2_dof']:.3f}")
        all6 = DATA["ch"]["magnetization_fss"]["all6"]
        bs = all6.get("bootstrap", {})
        print(f"all-L bootstrap eta={bs.get('eta_mean')}  std={bs.get('eta_std')}  chi2/dof={all6.get('free', {}).get('chi2_dof')}")
        check_num("L2:eta_ch_Lle96", fr["eta"], 0.2356, 4, hard=False)
        check_num("L2:eta_ch_chi2_Lle96", fr["chi2_dof"], 0.621, 3, hard=False)
        fq = DATA["p128"].get("fixed_quarter", {})
        if fq:
            check_num("L2:eta=1/4 chi2/dof", fq.get("chi2_dof", 0), 1.33, 2, hard=False)
    if "tail" in DATA:
        print("\n--- tab:weight-tail-prefix terminal ---")
        for L, rec in DATA["tail"]["records"].items():
            t = rec["terminal"]
            print(L, {k: t.get(k) for k in list(t)[:8]})
    if "tau" in DATA:
        print("\n--- tab:tauint ---")
        for L, rec in DATA["tau"].items():
            loc, snf = rec.get("local", {}), rec.get("snf_imh", {})
            print(f"L={L} local.mag={loc.get('mag')}  snf.mag={snf.get('mag')}  acc={rec.get('snf_acc')}")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _tabular_body(tex: str) -> str:
    m = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", tex, re.S)
    return m.group(0) if m else tex


def _tabular_body_from_label(tex: str, label: str) -> str | None:
    idx = tex.find(r"\label{" + label + "}")
    if idx < 0:
        return None
    window = tex[idx: idx + 80000]
    m = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", window, re.S)
    return m.group(0) if m else None


def _ols(x, y):
    import numpy as np
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    b, a = np.polyfit(x, y, 1)
    r = y - a - b * x
    s2 = (r ** 2).sum() / (n - 2)
    sxx = ((x - x.mean()) ** 2).sum()
    sb = math.sqrt(s2 / sxx)
    sa = math.sqrt(s2 * (1.0 / n + x.mean() ** 2 / sxx))
    return a, b, sa, sb


def figure_varw() -> Path | None:
    if "rean" not in DATA:
        record("fig_varw", "SKIP", "no reanalysis json")
        return None
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rep = DATA["rean"]
    LS = [16, 32, 48, 64, 96, 128]
    NSTEP = 64
    vt = {m: {int(l): v for l, v in rep["var_table"][m].items()} for m in ("snf", "ne")}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    colors = {"snf": "#0072B2", "ne": "#D55E00"}
    labels = {"snf": "SNF", "ne": "NE-MCMC"}
    markers = {"snf": "o", "ne": "s"}
    ax = axes[0]
    V = np.array([l * l for l in LS], float)
    for m in ("ne", "snf"):
        var = np.array([vt[m][l][0] for l in LS])
        err = np.array([vt[m][l][1] for l in LS])
        ax.errorbar(V, var, yerr=err, marker=markers[m], ms=4, ls="none",
                    color=colors[m], label=labels[m], zorder=5, capsize=2, elinewidth=0.9)
        a, b, sa, sb = _ols(np.log(V), np.log(var))
        xf = np.linspace(math.log(V[0] * 0.75), math.log(V[-1] * 1.35), 60)
        ax.plot(np.exp(xf), np.exp(a + b * xf), color=colors[m], lw=1.0, alpha=0.9)
        x0 = np.log(V).mean()
        band = np.sqrt(sa ** 2 + (sb * (xf - x0)) ** 2)
        ax.fill_between(np.exp(xf), np.exp(a + b * xf - band), np.exp(a + b * xf + band),
                        color=colors[m], alpha=0.18, lw=0)
    c0 = vt["ne"][16][0] / (16 * 16)
    xg = np.array([V[0] * 0.75, V[-1] * 1.35])
    ax.plot(xg, 0.55 * c0 * xg, ls="--", color="0.45", lw=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$V=L^2$")
    ax.set_ylabel(r"$\mathrm{var}\,W$")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax = axes[1]
    for m in ("ne", "snf"):
        var = np.array([vt[m][l][0] for l in LS])
        err = np.array([vt[m][l][1] for l in LS])
        ax.errorbar(V, var * NSTEP / V, yerr=err * NSTEP / V, marker=markers[m],
                    ms=4, ls="-", lw=0.9, color=colors[m], capsize=2, elinewidth=0.9)
    s5 = rep.get("stage5_offcritical", {})
    for row in s5.get("grid_beta125", []):
        L = row["L"]
        y = row["W_var"] * row["n_step"] / (L * L)
        mk = "s" if row["method"] == "NE" else "o"
        ax.scatter(L * L, y, marker=mk, facecolors="none", edgecolors="0.35", s=18, zorder=4)
    ax.set_xscale("log")
    ax.set_xlabel(r"$V=L^2$")
    ax.set_ylabel(r"$\mathrm{var}(W)\,n_{\mathrm{step}}/V$")
    fig.tight_layout()
    out = PATHS["OUT"] / "figures" / "fig_varw.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=160)
    plt.close(fig)
    record("fig_varw", "PASS", str(out))
    return out


def _ess_tex(x: float) -> str:
    """Fixed-point token that parse_tex_number accepts (no scientific notation)."""
    if x >= 0.01:
        return f"{x:.4f}".rstrip("0").rstrip(".")
    return f"{x:.8f}".rstrip("0")


def _tex_pm(val: float, err: float | None) -> str:
    if err is None or err <= 0:
        return f"{val:.6g}"
    if err >= 1:
        return f"{val:.0f}({max(1, int(round(err)))})"
    dec = max(0, -int(math.floor(math.log10(err))))
    scaled = int(round(err * 10 ** dec))
    if scaled >= 10 and dec > 0:
        dec -= 1
        scaled = int(round(err * 10 ** dec))
    if scaled < 1:
        scaled = 1
    return f"{val:.{dec}f}({scaled})"


def synthesize_table_eta() -> Path | None:
    """Lost 7-col matched SNF/NE table, rebuilt from stage34_weights_obs."""
    if "rean" not in DATA:
        record("synth:table_eta", "SKIP", "no reanalysis")
        return None
    obs = DATA["rean"].get("stage34_weights_obs", {})
    lines = [
        r"\begin{tabular}{ccccccc}",
        r"$L$ & $\chi$ SNF & $|m|$ SNF & ESS SNF & $\chi$ NE & $|m|$ NE & ESS NE \\",
        r"\hline",
    ]
    for L in (16, 32, 64, 128):
        cells = []
        for meth in ("snf", "ne"):
            blk = obs.get(f"{meth}_L{L}", {}).get("streams", {}).get("v1", {})
            o = blk.get("obs") or {}
            if not o:
                record(f"synth:table_eta_{meth}_L{L}", "FAIL", "missing obs", hard=True)
                cells.append(("MISSING", "MISSING", "MISSING"))
                continue
            cells.append((
                _tex_pm(float(o["chi"]), float(o["chi_err_jk"])),
                _tex_pm(float(o["mag"]), float(o["mag_err_jk"])),
                _ess_tex(float(blk["ESS_frac"])),
            ))
        (cs, ms, es), (cn, mn, en) = cells
        lines.append(f"{L} & {cs} & {ms} & {es} & {cn} & {mn} & {en} \\\\")
    lines.append(r"\end{tabular}")
    text = "\n".join(lines) + "\n"
    dest = PATHS["STAGE"] / "table_eta.tex"
    dest.write_text(text, encoding="utf-8")
    shutil.copy2(dest, PATHS["OUT"] / "tables" / "table_eta.tex")
    print("--- synthesized table_eta.tex ---")
    print(text)
    ne16 = obs.get("ne_L16", {}).get("streams", {}).get("v1", {}).get("ESS_frac")
    if ne16 is not None:
        check_num("synth:ESS_ne_L16", float(ne16), 0.767, 3, hard=True)
    record("synth:table_eta", "PASS", str(dest))
    return dest


def _run_gen(script: Path, replacements: list[tuple[str, str]], extra_globals=None,
             argv=None, stubs=(), name="__main__") -> dict:
    import sys
    import types
    src = script.read_text(encoding="utf-8")
    for a, b in replacements:
        src = src.replace(a, b)
    sdir = PATHS["STAGE"] / "scripts"
    sdir.mkdir(parents=True, exist_ok=True)
    dest = sdir / script.name
    dest.write_text(src, encoding="utf-8")
    ns = {"__name__": name, "__file__": str(dest)}
    if extra_globals:
        ns.update(extra_globals)
    for stub in stubs:
        if stub not in sys.modules:
            sys.modules[stub] = types.ModuleType(stub)
    old_cwd = os.getcwd()
    old_argv = sys.argv
    try:
        if argv is not None:
            sys.argv = list(argv)
        os.chdir(PATHS["STAGE"])
        try:
            exec(compile(src, str(dest), "exec"), ns, ns)
        except SystemExit as e:
            if e.code not in (0, None):
                raise
    finally:
        os.chdir(old_cwd)
        sys.argv = old_argv
    return ns


def _harvest_named(stems: list[str]) -> list[Path]:
    found = []
    stage = PATHS["STAGE"]
    figdir = PATHS["OUT"] / "figures"
    candidates = []
    for p in list(stage.glob("fig_*")) + list(stage.rglob("fig_*")):
        if p.suffix.lower() in {".pdf", ".png"} and "scripts" not in p.parts:
            candidates.append(p)
    want = set(stems)
    seen = set()
    for p in candidates:
        stem = p.name.split(".")[0]
        if stem not in want:
            continue
        dest = figdir / p.name
        if dest.resolve() == p.resolve():
            if dest not in found:
                found.append(dest)
            continue
        shutil.copy2(p, dest)
        if dest not in seen:
            found.append(dest)
            seen.add(dest)
    return found


def _seed_stage() -> None:
    stage = PATHS["STAGE"]
    for t in PATHS["PKG"].glob("table_*.tex"):
        if "_backup_" in t.name:
            continue
        shutil.copy2(t, stage / t.name)
    data_src = PATHS["PKG"] / "data"
    if data_src.is_dir():
        shutil.copytree(data_src, stage / "data", dirs_exist_ok=True)
    multi = PATHS["MULTI"]
    if multi.is_dir():
        shutil.copytree(multi, stage / "analysis_multichannel_eta_20260730", dirs_exist_ok=True)
    synthesize_table_eta()


def _pkg_stage_reps() -> list[tuple[str, str]]:
    pkg, stage = PATHS["PKG"], PATHS["STAGE"]
    return [
        (str(pkg), str(stage)),
        (str(pkg).replace("\\", "\\\\"), str(stage).replace("\\", "\\\\")),
    ]


def figure_reliability() -> None:
    script = PATHS["PKG"] / "scripts" / "build_main_reliability_20260802.py"
    if not script.is_file():
        record("fig:fig_reliability", "SKIP", "no script")
        return
    try:
        _run_gen(script, _pkg_stage_reps())
        moved = _harvest_named(["fig_reliability"])
        record("fig:fig_reliability", "PASS" if moved else "FAIL",
               f"{len(moved)} files", hard=False)
    except Exception as e:
        record("fig:fig_reliability", "FAIL", f"{type(e).__name__}: {e}", hard=False)
        traceback.print_exc()


def figure_main_usetex() -> None:
    """fig_method, fig_performance, fig_app_chi via make_main_figures (+ unified)."""
    import sys
    import types
    tags = ["fig_method", "fig_performance", "fig_app_chi"]
    if not shutil.which("latex"):
        record("fig:usetex", "SKIP", "latex not on PATH; published PDFs used")
        return
    unified = PATHS["PKG"] / "scripts" / "make_main_figures_unified.py"
    main = PATHS["PKG"] / "scripts" / "make_main_figures.py"
    if not unified.is_file() or not main.is_file():
        record("fig:usetex", "SKIP", "missing make_main_figures scripts")
        return
    stage = PATHS["STAGE"]
    import matplotlib as mpl
    try:
        u_src = unified.read_text(encoding="utf-8")
        u_src = u_src.replace(
            "ROOT = Path(__file__).resolve().parent",
            f"ROOT = Path(r'{stage}')",
        )
        for name in ("fig_method", "fig_performance", "fig_app_chi",
                     "fig_main_method", "fig_main_performance",
                     "fig_app_susceptibility_beta112"):
            needle = f'fig.savefig(ROOT / "{name}.pdf")'
            if needle in u_src:
                u_src = u_src.replace(
                    needle,
                    needle + f'\n    fig.savefig(ROOT / "{name}.png", dpi=160)',
                )
        dest_u = stage / "scripts" / unified.name
        dest_u.parent.mkdir(parents=True, exist_ok=True)
        dest_u.write_text(u_src, encoding="utf-8")
        mod = types.ModuleType("make_main_figures_unified")
        mod.__file__ = str(dest_u)
        exec(compile(u_src, str(dest_u), "exec"), mod.__dict__)
        sys.modules["make_main_figures_unified"] = mod

        m_src = main.read_text(encoding="utf-8")
        for name in ("fig_method", "fig_performance", "fig_app_chi"):
            needle = f'fig.savefig(base.ROOT / "{name}.pdf")'
            if needle in m_src:
                m_src = m_src.replace(
                    needle,
                    needle + f'\n    fig.savefig(base.ROOT / "{name}.png", dpi=160)',
                )
        dest_m = stage / "scripts" / main.name
        dest_m.write_text(m_src, encoding="utf-8")
        ns = {"__name__": "__main__", "__file__": str(dest_m)}
        old_cwd = os.getcwd()
        try:
            os.chdir(stage)
            exec(compile(m_src, str(dest_m), "exec"), ns, ns)
        finally:
            os.chdir(old_cwd)
        moved = _harvest_named(tags)
        record("fig:usetex", "PASS" if moved else "FAIL",
               f"{[p.name for p in moved]}", hard=False)
    except Exception as e:
        record("fig:usetex", "FAIL", f"{type(e).__name__}: {e}", hard=False)
        traceback.print_exc()
    finally:
        mpl.rcdefaults()
        mpl.use("Agg")


def figure_transport() -> None:
    import hashlib
    script = PATHS["PKG"] / "scripts" / "plot_xy_transport_coefficients.py"
    tjson = PATHS["MULTI"] / "transport_coefficients_L64_20260809.json"
    if not script.is_file() or not tjson.is_file():
        record("fig:fig_app_transport", "SKIP", "missing script or json")
        return
    meta = json.loads(tjson.read_text(encoding="utf-8"))
    ckpt = Path(meta["checkpoint"])
    if not ckpt.is_file():
        record("fig:fig_app_transport", "SKIP", f"missing ckpt {ckpt}")
        return
    h = hashlib.sha256()
    with ckpt.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    check_str("fig:transport_sha256", digest, meta["checkpoint_sha256"], hard=True)
    out = PATHS["STAGE"] / "fig_app_transport.pdf"
    try:
        _run_gen(
            script, [],
            argv=[script.name, "--checkpoint", str(ckpt),
                  "--output", str(out),
                  "--summary", str(PATHS["OUT"] / "transport_summary.json")],
        )
        moved = _harvest_named(["fig_app_transport"])
        record("fig:fig_app_transport", "PASS" if moved else "FAIL",
               f"{len(moved)} files", hard=False)
    except SystemExit as e:
        record("fig:fig_app_transport", "FAIL", f"SystemExit {e}", hard=False)
    except Exception as e:
        record("fig:fig_app_transport", "FAIL", f"{type(e).__name__}: {e}", hard=False)
        traceback.print_exc()


def figure_errors() -> None:
    script = PATHS["PKG"] / "scripts" / "plot_xy_error_diagnostics_20260809.py"
    if not script.is_file():
        record("fig:fig_app_errors", "SKIP", "no script")
        return
    try:
        _run_gen(
            script,
            [("    L = max(diag)\n", "    if not diag:\n        return\n    L = max(diag)\n")],
            argv=[script.name, "--source", str(PATHS["XY"]), "--output", str(PATHS["STAGE"])],
        )
        e = _harvest_named(["fig_app_errors"])
        b = _harvest_named(["fig_app_block"])
        record("fig:fig_app_errors", "PASS" if e else "FAIL", f"{len(e)} files", hard=False)
        if b:
            record("fig:fig_app_block", "PASS", f"{len(b)} files", hard=False)
        else:
            record("fig:fig_app_block", "SKIP", "no diag_paired_L*.npz; published PDF kept")
    except SystemExit as e:
        record("fig:fig_app_errors", "FAIL", f"SystemExit {e}", hard=False)
    except Exception as e:
        record("fig:fig_app_errors", "FAIL", f"{type(e).__name__}: {e}", hard=False)
        traceback.print_exc()


def figure_tail() -> None:
    script = PATHS["PKG"] / "scripts" / "audit_xy_weight_tail_prefix.py"
    if not script.is_file() or "tail" not in DATA:
        record("fig:fig_app_tail", "SKIP", "no script or tail json")
        return
    try:
        ns = _run_gen(
            script,
            [
                ('if __name__ == "__main__":\n    raise SystemExit(main())',
                 'if __name__ == "__main__":\n    pass'),
                ("if __name__ == '__main__':\n    raise SystemExit(main())",
                 "if __name__ == '__main__':\n    pass"),
            ],
            stubs=("psutil",),
            name="audit_xy_weight_tail_prefix",
        )
        plot_prefix = ns.get("plot_prefix")
        if plot_prefix is None:
            raise RuntimeError("plot_prefix not found after exec")
        tail = DATA["tail"]
        plot_prefix(tail["records"], tail.get("external_L128_checks") or [], PATHS["STAGE"])
        src_pdf = PATHS["STAGE"] / "fig_weight_tail_prefix.pdf"
        src_png = PATHS["STAGE"] / "fig_weight_tail_prefix.png"
        if src_pdf.is_file():
            shutil.copy2(src_pdf, PATHS["OUT"] / "figures" / "fig_app_tail.pdf")
            shutil.copy2(src_pdf, PATHS["STAGE"] / "fig_app_tail.pdf")
        if src_png.is_file():
            shutil.copy2(src_png, PATHS["OUT"] / "figures" / "fig_app_tail.png")
        moved = _harvest_named(["fig_app_tail"])
        ok = (PATHS["OUT"] / "figures" / "fig_app_tail.pdf").is_file()
        record("fig:fig_app_tail", "PASS" if ok else "FAIL", f"{len(moved)} files", hard=False)
    except Exception as e:
        record("fig:fig_app_tail", "FAIL", f"{type(e).__name__}: {e}", hard=False)
        traceback.print_exc()


def figure_observables() -> None:
    src_path = PATHS["XY"] / "make_physics_curves.py"
    if not src_path.is_file():
        record("fig:fig_app_observables", "SKIP", "no make_physics_curves.py")
        return
    try:
        src = src_path.read_text(encoding="utf-8")
        src = src.replace(
            "HERE = os.path.dirname(os.path.abspath(__file__))",
            f"HERE = r'{PATHS['XY']}'",
        )
        src = src.replace(
            "OUT = os.path.join(HERE, 'figures_prd')",
            f"OUT = r'{PATHS['STAGE']}'",
        )
        dest = PATHS["STAGE"] / "scripts" / src_path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(src, encoding="utf-8")
        import sys
        if str(PATHS["XY"]) not in sys.path:
            sys.path.insert(0, str(PATHS["XY"]))
        ns = {"__name__": "__main__", "__file__": str(dest)}
        old_cwd = os.getcwd()
        try:
            os.chdir(PATHS["STAGE"])
            exec(compile(src, str(dest), "exec"), ns, ns)
        finally:
            os.chdir(old_cwd)
        phys = PATHS["STAGE"] / "fig_physics_observables.pdf"
        if phys.is_file():
            shutil.copy2(phys, PATHS["OUT"] / "figures" / "fig_app_observables.pdf")
            shutil.copy2(phys, PATHS["STAGE"] / "fig_app_observables.pdf")
        png = PATHS["STAGE"] / "fig_physics_observables.png"
        if png.is_file():
            shutil.copy2(png, PATHS["OUT"] / "figures" / "fig_app_observables.png")
        ok = (PATHS["OUT"] / "figures" / "fig_app_observables.pdf").is_file()
        record("fig:fig_app_observables", "PASS" if ok else "FAIL", str(phys), hard=False)
    except Exception as e:
        record("fig:fig_app_observables", "FAIL", f"{type(e).__name__}: {e}", hard=False)
        traceback.print_exc()


def figures() -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    written = []
    for p in PATHS["PKG"].glob("fig_*.pdf"):
        shutil.copy2(p, PATHS["OUT"] / "reference" / p.name)
    pngdir = PATHS["PKG"] / "figures_png"
    if pngdir.is_dir():
        for p in pngdir.glob("fig_*.png"):
            shutil.copy2(p, PATHS["OUT"] / "reference" / p.name)

    _seed_stage()
    v = figure_varw()
    if v:
        written.append(v)

    jobs = [
        ("plot_free_energy_closure_20260811.py", "fig_app_free_energy"),
        ("plot_exactness_raw_reweighted_20260811.py", "fig_app_reweight"),
        ("plot_tau_int_notitle_20260811.py", "fig_app_tauint"),
        ("plot_training_varw_optimizer_steps_20260811.py", "fig_app_train"),
        ("build_main_bkt_payoff_20260802.py", "fig_stiffness"),
    ]
    scripts = PATHS["PKG"] / "scripts"
    for name, tag in jobs:
        script = scripts / name
        if not script.is_file():
            record(f"fig:{tag}", "SKIP", f"no {name}")
            continue
        try:
            _run_gen(script, _pkg_stage_reps())
            stems = [tag, "fig_app_mag"] if tag == "fig_stiffness" else [tag]
            moved = _harvest_named(stems)
            record(f"fig:{tag}", "PASS" if moved else "FAIL",
                   f"{name} -> {len(moved)} files", hard=False)
            written.extend(moved)
        except Exception as e:
            record(f"fig:{tag}", "FAIL", f"{type(e).__name__}: {e}", hard=False)
            traceback.print_exc()

    figure_reliability()
    figure_transport()
    figure_errors()
    figure_tail()
    figure_observables()
    figure_main_usetex()

    for p in PATHS["PKG"].glob("fig_*.pdf"):
        dest = PATHS["OUT"] / "figures" / p.name
        if not dest.exists():
            shutil.copy2(p, dest)
            record(f"fig:{p.stem}:passthrough", "PASSTHROUGH", "copied published PDF")
            written.append(dest)
        else:
            written.append(dest)
    return written


def live_smoke(run: bool = False) -> None:
    if not run:
        print("RUN_LIVE_SMOKE = False; live smoke does not regenerate any published number.")
        record("live_smoke", "SKIP", "RUN_LIVE_SMOKE=False")
        return
    record("live_smoke", "SKIP", "not implemented in this reconstruction helper (use L16_min notebook)")


def write_report() -> Path:
    out = PATHS["OUT"] / "report.json"
    n = {"PASS": 0, "FAIL": 0, "SKIP": 0, "PASSTHROUGH": 0}
    hard_fail = []
    l3_ran = sum(1 for r in REPORT if r["tag"].startswith("L3:") and r["status"] in ("PASS", "FAIL"))
    if l3_ran < 20:
        record("report:L3_coverage", "FAIL", f"only {l3_ran} L3 checks ran", hard=True)
    for r in REPORT:
        n[r["status"]] = n.get(r["status"], 0) + 1
        if r["status"] == "FAIL" and r.get("hard"):
            hard_fail.append(r)
    payload = {"counts": n, "hard_fail": hard_fail, "items": REPORT}
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md = PATHS["OUT"] / "report.md"
    lines = ["# paper_runall report", "", f"counts = {n}", ""]
    for r in REPORT:
        lines.append(f"- {r['status']} `{r['tag']}` {r.get('detail','')}")
    lines += [
        "",
        "## Not reconstructed from raw trajectories",
        "- Production ensembles and L>=32 training (GPU-days).",
        "- `fig_method` is regenerated when LaTeX is on PATH; otherwise the published PDF is copied.",
        "- `tab:stepcount` is a protocol table (L1 TeX identity only).",
        "- Lost `table_eta.tex` is synthesized from `stage34_weights_obs` for reliability/chi.",
        "- Crooks/BAR development reverse path is not a production ΔF.",
        "- L=128: empirical tail makes second-moment ESS diagnostics unstable at present N; moments of e^{-W} exist at finite L.",
    ]
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\ncounts {n}")
    print("wrote", out)
    print("wrote", md)
    if hard_fail:
        raise AssertionError(f"{len(hard_fail)} hard FAIL(s): {[x['tag'] for x in hard_fail]}")
    return out


def run_all(vsc_ipynb_file=None, live_smoke_flag: bool = False) -> dict:
    REPORT.clear()
    setup(vsc_ipynb_file)
    preflight()
    load_data()
    assert_frozen()
    tables()
    figures()
    live_smoke(live_smoke_flag)
    write_report()
    return {"paths": {k: str(v) for k, v in PATHS.items()}, "report": REPORT}


if __name__ == "__main__":
    run_all()
