import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logsumexp


ROOT = Path(r"D:\thermohmcsnf2d\xy_snf")
OUT = ROOT / "analysis_submission_closure_20260809"
BETA = 1.12
OBS = ("energy", "mag", "chi", "cv", "vortex")


def values(s, L):
    sw, swm, swm2, swe, swe2, swv = s
    m = swm / sw
    e = swe / sw
    return {
        "energy": e / (L * L),
        "mag": m,
        "chi": BETA * L * L * (swm2 / sw - m * m),
        "cv": BETA * BETA / (L * L) * (swe2 / sw - e * e),
        "vortex": swv / sw,
    }


def summarize(W, M, E, VORTEX, L, weighted, block=512):
    if weighted:
        a = np.exp(-W - np.max(-W))
    else:
        a = np.ones_like(W)
    nblock = len(W) // block
    n = nblock * block
    a, M, E, VORTEX = a[:n], M[:n], E[:n], VORTEX[:n]
    b = np.column_stack((a, a * M, a * M * M, a * E, a * E * E, a * VORTEX))
    b = b.reshape(nblock, block, 6).sum(axis=1)
    total = b.sum(axis=0)
    central = values(total, L)
    jk = {k: [] for k in OBS}
    for row in b:
        v = values(total - row, L)
        for k in OBS:
            jk[k].append(v[k])
    out = {}
    for k in OBS:
        x = np.asarray(jk[k])
        err = math.sqrt((nblock - 1) / nblock * np.sum((x - x.mean()) ** 2))
        out[k] = float(central[k])
        out[k + "_err"] = float(err)
    if weighted:
        out["ess"] = float(a.sum() ** 2 / np.sum(a * a))
        out["ess_frac"] = out["ess"] / n
        out["max_weight"] = float(a.max() / a.sum())
    out["N"] = int(n)
    out["n_blocks"] = int(nblock)
    return out


def reference_for(L):
    data = json.loads((ROOT / "eval_physics_all.json").read_text(encoding="utf-8"))
    cells = data["cells_by_L"][str(L)]
    for cell in cells.values():
        if abs(float(cell["beta_tar"]) - BETA) < 1e-12:
            return cell["wolff_ref"]
    raise KeyError((L, BETA))


def observable_audit():
    rows = []
    nested = {}
    for L in (16, 32, 64):
        ref = reference_for(L)
        nested[str(L)] = {"reference": ref}
        for method in ("ne", "snf"):
            path = ROOT / "configs_eta" / f"L{L}_{method}_b1.12.npz"
            with np.load(path, allow_pickle=False) as z:
                W = np.asarray(z["W"], dtype=np.float64)
                M = np.asarray(z["M"], dtype=np.float64)
                E = np.asarray(z["E"], dtype=np.float64)
                vortex = np.asarray(z["vortex"], dtype=np.float64)
            raw = summarize(W, M, E, vortex, L, False)
            corrected = summarize(W, M, E, vortex, L, True)
            nested[str(L)][method] = {"source": str(path), "raw": raw, "corrected": corrected}
            for view, result in (("raw", raw), ("corrected", corrected)):
                for obs in OBS:
                    sigma = math.hypot(result[obs + "_err"], float(ref[obs + "_err"]))
                    rows.append({
                        "L": L,
                        "method": method.upper(),
                        "view": view,
                        "observable": obs,
                        "estimate": result[obs],
                        "error": result[obs + "_err"],
                        "reference": float(ref[obs]),
                        "reference_error": float(ref[obs + "_err"]),
                        "signed_pull": (result[obs] - float(ref[obs])) / sigma,
                        "ess": corrected.get("ess", float("nan")),
                    })
    with (OUT / "observable_raw_reweighted.json").open("w", encoding="utf-8") as f:
        json.dump(nested, f, indent=2)
    with (OUT / "tables" / "observable_raw_reweighted.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    make_observable_figure(rows)
    return nested


def make_observable_figure(rows):
    labels = {
        "energy": r"$E/V$",
        "mag": r"$\langle|m|\rangle$",
        "chi": r"$\chi$",
        "cv": r"$C_v$",
        "vortex": r"$\rho_v$",
    }
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True)
    axes = axes.ravel()
    for ax, obs, tag in zip(axes, OBS, "abcde"):
        for view, marker, color, label in (
            ("raw", "o", "#B65C45", "raw endpoint"),
            ("corrected", "s", "#2A6F9E", "SNIS corrected"),
        ):
            rr = [r for r in rows if r["method"] == "SNF" and r["view"] == view and r["observable"] == obs]
            ax.plot([r["L"] for r in rr], [r["signed_pull"] for r in rr], marker=marker, color=color, lw=1.2, label=label)
        ax.axhline(0, color="0.25", lw=0.8)
        ax.axhspan(-2, 2, color="0.85", alpha=0.35)
        ax.set_xscale("log", base=2)
        ax.set_xticks([16, 32, 64])
        ax.set_xticklabels(["16", "32", "64"])
        ax.set_title(f"({tag}) {labels[obs]}", loc="left", fontsize=9)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("signed pull")
    axes[3].set_ylabel("signed pull")
    axes[3].set_xlabel("$L$")
    axes[4].set_xlabel("$L$")
    axes[5].axis("off")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    axes[5].legend(handles, legend_labels, loc="center", frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / "figures" / f"fig_exactness_raw_reweighted.{ext}", dpi=220 if ext == "png" else None)
    plt.close(fig)


def jarzynski_forward(W):
    return float(-(logsumexp(-W) - math.log(len(W))))


def jarzynski_reverse(W):
    return float(logsumexp(-W) - math.log(len(W)))


def bar(WF, WR):
    def f(df):
        return float(expit(df - WF).mean() - expit(-df - WR).mean())
    lo = min(float(WF.min()), float(-WR.max())) - 20
    hi = max(float(WF.max()), float(-WR.min())) + 20
    return float(brentq(f, lo, hi))


def crooks_logistic(WF, WR):
    stride_f = max(1, len(WF) // 12000)
    stride_r = max(1, len(WR) // 12000)
    w = np.concatenate((WF[::stride_f], -WR[::stride_r]))
    y = np.concatenate((np.ones(len(WF[::stride_f])), np.zeros(len(WR[::stride_r]))))
    def loss(q):
        z = q[0] * w + q[1]
        return float(np.logaddexp(0, z).sum() - np.dot(y, z))
    q = minimize(loss, np.array([1.0, 138.5]), method="Nelder-Mead")
    return {"slope": float(q.x[0]), "intercept": float(q.x[1]), "crossing": float(-q.x[1] / q.x[0])}


def crooks_audit():
    path = ROOT / "crooks_overlap_v3_L16.npz"
    out = {"source": str(path), "role": "development_reverse_path_audit_not_production_exactness"}
    with np.load(path, allow_pickle=True) as z:
        for method in ("ne", "snf"):
            WF = np.asarray(z[f"WF_{method}"], dtype=np.float64)
            WR = np.asarray(z[f"WR_{method}"], dtype=np.float64)
            out[method] = {
                "jarzynski_forward": jarzynski_forward(WF),
                "jarzynski_reverse": jarzynski_reverse(WR),
                "bar_corrected": bar(WF, WR),
                "bar_stored_buggy": float(z[f"dF_BAR_{method}"]),
                "crooks_logistic": crooks_logistic(WF, WR),
                "N_forward": int(len(WF)),
                "N_reverse": int(len(WR)),
            }
    (OUT / "crooks_bar_sign_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    (OUT / "tables").mkdir(exist_ok=True)
    result = {"observable_audit": observable_audit(), "crooks_audit": crooks_audit()}
    (OUT / "closure_reanalysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "out": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
