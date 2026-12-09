import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("XY_SNF_ROOT", ".")) / "tau_int_chains.json"


def main():
    d = json.loads(SOURCE.read_text(encoding="utf-8"))
    sizes = sorted(int(k) for k in d)
    L = np.array(sizes, float)

    def get(method, observable):
        return np.array([d[str(int(x))][method][observable]["tau"] for x in L])

    acc = np.array([d[str(int(x))]["snf_acc"] for x in L])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    mask = L <= 64
    Lm = L[mask]
    colors = {"mag": "C0", "chi": "C3", "energy": "C2"}
    labels = {"mag": r"$|m|$", "chi": r"$\chi$", "energy": r"$E$"}
    for observable in ["mag", "chi", "energy"]:
        ax1.plot(Lm, get("local", observable)[mask], "o-", color=colors[observable], label=f"local {labels[observable]}")
        ax1.plot(Lm, get("snf_imh", observable)[mask], "s--", color=colors[observable], mfc="none", label=f"SNF-IMH {labels[observable]}")
    tlm = get("local", "mag")[mask]
    p = np.polyfit(np.log(Lm), np.log(tlm), 1)
    fit_l = np.linspace(Lm.min(), Lm.max(), 50)
    ax1.plot(fit_l, np.exp(p[1]) * fit_l ** p[0], ":", color="C0", alpha=0.6, label=fr"local $|m|\sim L^{{{p[0]:.2f}}}$")
    ax1.axhline(0.5, color="gray", lw=0.8)
    ax1.text(Lm[0], 0.52, "IID limit 1/2", fontsize=8, color="gray")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(Lm)
    ax1.set_xticklabels([int(x) for x in Lm])
    ax1.set_xlabel("$L$")
    ax1.set_ylabel(r"$\tau_{\rm int}$ (saved sweeps)")
    ax1.text(-0.08, 1.03, "(a)", transform=ax1.transAxes, ha="left", va="bottom", fontweight="bold")
    ax1.legend(fontsize=7, ncol=2)
    ax1.grid(alpha=0.3, which="both")
    ax2.plot(L, acc, "D-", color="C4")
    for x, a in zip(L, acc):
        ax2.annotate(f"{a:.2f}", (x, a), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax2.axhline(0.0, color="gray", lw=0.6)
    ax2.axvspan(90, 180, color="red", alpha=0.06)
    ax2.text(128, 0.5, "IMH collapses\n(use reweighting)", fontsize=8, color="C3", ha="center", va="center")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(L)
    ax2.set_xticklabels([int(x) for x in L])
    ax2.set_xlabel("$L$")
    ax2.set_ylabel("SNF-IMH acceptance")
    ax2.text(-0.08, 1.03, "(b)", transform=ax2.transAxes, ha="left", va="bottom", fontweight="bold")
    ax2.set_ylim(-0.03, 1.0)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "fig_app_tauint.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "fig_app_tauint.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
