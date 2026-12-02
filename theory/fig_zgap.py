"""F1 headline figure (ledger row F1): integrated autocorrelation time of the
susceptibility, in sweep-equivalent units, versus the second-moment
correlation length, log-log, one series per algorithm:

  SU(2) Wolff                  su2/out*/su2_wolff_*.json   (nested schema)
  SU(2) local Metropolis       su2/out*/su2_local_*.json   (nested schema)
  SU(3) CM heat bath           su3/out*/scan_*.json, n_or == 0  (flat schema)
  SU(3) CM heat bath + OR      su3/out*/scan_*.json, n_or >= 1  (flat schema)

The SU(3) files carry an n_or field (overrelaxation sweeps mixed into the
Cabibbo-Marinari update); pure heat bath and heat bath + OR have different
dynamics, so they are drawn as separate series rather than averaged.

Designed to be re-run as data lands: every series is optional, duplicate
(L, beta) points are resolved by preferring the run with more measurements
(tie: newer file), and the sidecar caption file states exactly which files
were found, used, and superseded.  Missing series are listed as absent.

Outputs (next to this script): fig_zgap.pdf, fig_zgap.png,
fig_zgap_caption.txt.  CPU only; matplotlib Agg; RAM negligible.

Plot rules: no title, small top-left panel tag, simple legend, vector PDF +
PNG, weighted-fit slope (= z) annotated in the legend for every series with
at least three points (weights 1/sigma_lnTau^2, sigma_lnTau = dtau/tau;
xi errors are drawn but not used in the fit).

Created 2026-08-13 (TeX integration round).  New file; edits nothing.
"""
import glob
import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # xy_snf


def _better(a, b):
    """Return the preferred record for one (L, beta): more n_meas, then newer."""
    if a is None:
        return b
    if (b["n_meas"], b["mtime"]) > (a["n_meas"], a["mtime"]):
        return b
    return a


def load_su2(pattern):
    """su2 per-point JSONs (nested schema).  Returns (points, used, skipped)."""
    best, seen, bad = {}, [], []
    for path in sorted(glob.glob(os.path.join(ROOT, "su2", "out*", pattern))):
        rel = os.path.relpath(path, ROOT)
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            xi = float(d["central"]["xi_2nd"])
            dxi = float(d.get("err_chain_bootstrap", {}).get("xi_2nd")
                        or d["err_chain_jackknife"]["xi_2nd"])
            rec = {"L": int(d["L"]), "beta": float(d["beta"]), "xi": xi,
                   "dxi": dxi,
                   "tau": float(d["tau_int"]["chi"]["tau_int_in_sweep_equiv"]),
                   "dtau": float(d["tau_int"]["chi"]["dtau_in_sweep_equiv"]),
                   "n_meas": int(d.get("n_meas", 0)),
                   "file": rel, "mtime": os.path.getmtime(path)}
        except Exception as exc:                      # unreadable / partial file
            bad.append((rel, repr(exc)))
            continue
        seen.append(rel)
        key = (rec["L"], round(rec["beta"], 4))
        best[key] = _better(best.get(key), rec)
    used = sorted(best.values(), key=lambda r: r["xi"])
    superseded = [r for r in seen
                  if r not in {u["file"] for u in used}]
    return used, superseded, bad


def load_su3():
    """su3 scan JSONs (flat schema), split by n_or."""
    best, seen, bad = {}, [], []
    for path in sorted(glob.glob(os.path.join(ROOT, "su3", "out*", "scan_*.json"))):
        rel = os.path.relpath(path, ROOT)
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            rec = {"L": int(d["L"]), "beta": float(d["beta"]),
                   "n_or": int(d.get("n_or", 0)),
                   "xi": float(d["xi2nd"]), "dxi": float(d["xi2nd_err"]),
                   "tau": float(d["tau_int_chi_sweeps"]),
                   "dtau": float(d["tau_int_chi_err"]),
                   "n_meas": int(d.get("n_meas", 0)),
                   "file": rel, "mtime": os.path.getmtime(path)}
        except Exception as exc:
            bad.append((rel, repr(exc)))
            continue
        seen.append(rel)
        key = (rec["n_or"], rec["L"], round(rec["beta"], 4))
        best[key] = _better(best.get(key), rec)
    series = {}
    for (n_or, _, _), rec in best.items():
        series.setdefault(n_or, []).append(rec)
    for pts in series.values():
        pts.sort(key=lambda r: r["xi"])
    used_files = {r["file"] for pts in series.values() for r in pts}
    superseded = [r for r in seen if r not in used_files]
    return series, superseded, bad


def wls_slope(points):
    """Weighted LS fit of ln tau = a + z ln xi.

    Returns (z, dz, chi2, dof).  When chi2/dof > 1 the slope error is
    inflated by sqrt(chi2/dof) (PDG scale factor), so a badly scattering
    series cannot report a deceptively small dz.
    """
    xs = [math.log(p["xi"]) for p in points]
    ys = [math.log(p["tau"]) for p in points]
    ws = [(p["tau"] / p["dtau"]) ** 2 if p["dtau"] > 0 else 1.0 for p in points]
    S = sum(ws)
    Sx = sum(w * x for w, x in zip(ws, xs))
    Sy = sum(w * y for w, y in zip(ws, ys))
    Sxx = sum(w * x * x for w, x in zip(ws, xs))
    Sxy = sum(w * x * y for w, x, y in zip(ws, xs, ys))
    delta = S * Sxx - Sx * Sx
    z = (S * Sxy - Sx * Sy) / delta
    a = (Sxx * Sy - Sx * Sxy) / delta
    dz = math.sqrt(S / delta)
    chi2 = sum(w * (y - a - z * x) ** 2 for w, x, y in zip(ws, xs, ys))
    dof = len(points) - 2
    if dof > 0 and chi2 / dof > 1.0:
        dz *= math.sqrt(chi2 / dof)
    return z, dz, chi2, dof


def main():
    wolff, wolff_old, wolff_bad = load_su2("su2_wolff_*.json")
    local, local_old, local_bad = load_su2("su2_local_*.json")
    su3, su3_old, su3_bad = load_su3()

    series = [("SU(2) Wolff", wolff, "o", "tab:blue"),
              ("SU(2) local Metropolis", local, "s", "tab:orange")]
    for n_or in sorted(su3):
        name = "SU(3) CM heat bath" + ("" if n_or == 0 else " + %d OR" % n_or)
        marker, color = (("^", "tab:green") if n_or else ("v", "tab:red"))
        series.append((name, su3[n_or], marker, color))

    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    caption = []
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    caption.append("fig_zgap: tau_int(chi) [sweep-equivalent units] vs xi_2nd,"
                   " log-log.  Generated %s by theory/fig_zgap.py." % stamp)
    caption.append("Weighted log-log fits (slope = z) use 1/sigma^2 weights "
                   "with sigma_lnTau = dtau/tau; xi error bars are shown but "
                   "not used in the fit; slope errors are inflated by "
                   "sqrt(chi2/dof) when chi2/dof > 1.  Series with fewer than "
                   "three points are drawn without a fit.")
    caption.append("Cross-checks against the agents' own fits: "
                   "su2/out5/scan_summary.json quotes Wolff z = -0.0031 +- "
                   "0.2775 (out5 point selection); su3/out/zfit_hb_or.json "
                   "quotes z = 1.684 +- 0.026 for the hb+or series.")
    caption.append("")

    any_points = False
    for name, pts, marker, color in series:
        if not pts:
            caption.append("SERIES ABSENT: %s (no readable files found)" % name)
            continue
        any_points = True
        label = "%s (%d pt%s)" % (name, len(pts), "s" if len(pts) > 1 else "")
        if len(pts) >= 3:
            z, dz, chi2, dof = wls_slope(pts)
            label = "%s, $z=%.2f\\pm%.2f$" % (name, z, dz)
            caption.append("SERIES %s: %d points, fit z = %+.4f +- %.4f "
                           "(chi2/dof = %.2f/%d)"
                           % (name, len(pts), z, dz, chi2, dof))
        else:
            caption.append("SERIES %s: %d point(s), no fit (need >= 3)"
                           % (name, len(pts)))
        for p in pts:
            caption.append("  point L=%-4d beta=%-6.3f xi_2nd=%8.4f(%.4f) "
                           "tau_int(chi)=%9.4f(%.4f) n_meas=%-6d  <- %s"
                           % (p["L"], p["beta"], p["xi"], p["dxi"], p["tau"],
                              p["dtau"], p["n_meas"], p["file"]))
        ax.errorbar([p["xi"] for p in pts], [p["tau"] for p in pts],
                    xerr=[p["dxi"] for p in pts], yerr=[p["dtau"] for p in pts],
                    fmt=marker, ms=4.5, lw=1.0, capsize=2, color=color,
                    label=label)
        if len(pts) >= 3:
            x0, x1 = min(p["xi"] for p in pts), max(p["xi"] for p in pts)
            a = math.exp(sum(math.log(p["tau"]) - z * math.log(p["xi"])
                             for p in pts) / len(pts))
            xs = [x0 * (x1 / x0) ** (i / 40.0) for i in range(41)]
            ax.plot(xs, [a * x ** z for x in xs], "--", lw=0.8, color=color,
                    alpha=0.7)

    superseded = wolff_old + local_old + su3_old
    bad = wolff_bad + local_bad + su3_bad
    if superseded:
        caption.append("")
        caption.append("Superseded duplicates (same L, beta, algorithm; a run "
                       "with more measurements or newer timestamp was used):")
        caption.extend("  " + f for f in superseded)
    if bad:
        caption.append("")
        caption.append("Unreadable/partial files skipped (scan in flight):")
        caption.extend("  %s : %s" % fb for fb in bad)

    ax.set_xscale("log")
    ax.set_yscale("log")
    # xi spans barely one decade: labeled ticks at 1-2-5 per decade, quiet minors
    ax.xaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlabel(r"$\xi_{\mathrm{2nd}}$")
    ax.set_ylabel(r"$\tau_{\mathrm{int}}(\chi)$  [sweep equivalents]")
    # panel tag sits just above the frame so the auto-placed legend can
    # never collide with it, wherever future data pushes the legend
    ax.text(0.0, 1.015, "(a)", transform=ax.transAxes, ha="left", va="bottom")
    if any_points:
        ax.legend(fontsize=6.5, frameon=False, loc="best")
    ax.grid(True, which="both", alpha=0.25, lw=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_zgap.pdf"))
    fig.savefig(os.path.join(HERE, "fig_zgap.png"), dpi=300)

    with open(os.path.join(HERE, "fig_zgap_caption.txt"), "w",
              encoding="utf-8", newline="\n") as f:
        f.write("\n".join(caption) + "\n")
    print("\n".join(caption))
    print("WROTE fig_zgap.pdf fig_zgap.png fig_zgap_caption.txt")


if __name__ == "__main__":
    main()
