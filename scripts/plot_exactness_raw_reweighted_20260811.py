import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("XY_SNF_ROOT", ".")) / "analysis_submission_closure_20260809/tables/observable_raw_reweighted.csv"
OBS = ("energy", "mag", "chi", "cv", "vortex")
LABELS = {
    "energy": r"$E/V$",
    "mag": r"$\langle|m|\rangle$",
    "chi": r"$\chi$",
    "cv": r"$C_v$",
    "vortex": r"$\rho_v$",
}


def main():
    with SOURCE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True)
    axes = axes.ravel()
    for ax, obs, tag in zip(axes, OBS, "abcde"):
        for view, marker, color, label in (
            ("raw", "o", "#B65C45", "raw endpoint"),
            ("corrected", "s", "#2A6F9E", "SNIS corrected"),
        ):
            rr = [r for r in rows if r["method"] == "SNF" and r["view"] == view and r["observable"] == obs]
            ax.plot([float(r["L"]) for r in rr], [float(r["signed_pull"]) for r in rr], marker=marker, color=color, lw=1.2, label=label)
        ax.axhline(0, color="0.25", lw=0.8)
        ax.axhspan(-2, 2, color="0.85", alpha=0.35)
        ax.set_xscale("log", base=2)
        ax.set_xticks([16, 32, 64])
        ax.set_xticklabels(["16", "32", "64"])
        ax.text(0.02, 0.96, f"({tag}) {LABELS[obs]}", transform=ax.transAxes, ha="left", va="top", fontsize=9)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("signed pull")
    axes[3].set_ylabel("signed pull")
    axes[3].set_xlabel("$L$")
    axes[4].set_xlabel("$L$")
    axes[5].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[5].legend(handles, labels, loc="center", frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "fig_app_reweight.pdf")
    fig.savefig(ROOT / "fig_app_reweight.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
