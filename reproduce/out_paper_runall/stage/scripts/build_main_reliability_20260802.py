from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "analysis_multichannel_eta_20260730"
ROBUSTNESS = ANALYSIS / "channel_robustness_current.json"
PSIS = ANALYSIS / "psis_tail_audit.json"
TABLE = ROOT / "table_eta.tex"
OUT_PDF = ROOT / "fig_reliability.pdf"
OUT_PNG = ROOT / "fig_reliability.png"
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREY = "#686868"
RED = "#D55E00"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def matched_ne_ess(path: Path) -> tuple[np.ndarray, np.ndarray]:
    sizes = []
    ess = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(
            r"\s*(16|32|64|128)\s*&\s*[^&]+&\s*[^&]+&\s*[^&]+"
            r"&\s*[^&]+&\s*[^&]+&\s*([^\\]+)\\\\",
            line,
        )
        if match:
            sizes.append(float(match.group(1)))
            ess.append(float(match.group(2).strip()))
    if sizes != [16.0, 32.0, 64.0, 128.0]:
        raise RuntimeError(f"unexpected matched rows: {sizes}")
    return np.asarray(sizes), np.asarray(ess)


def tag(ax: plt.Axes, text: str) -> None:
    ax.text(-0.10, 1.06, text, transform=ax.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="top")


def main() -> None:
    robust = load(ROBUSTNESS)
    psis = load(PSIS)
    sizes = np.asarray([16, 32, 48, 64, 96, 128.0])
    critical = robust["data"]
    snf_fraction = np.asarray([critical[str(int(L))]["ESS_abs"] / critical[str(int(L))]["N"] for L in sizes])
    psis_k = np.asarray([
        psis["records"][str(int(L))]["estimates"]["standard_psis_reff1"]["k_zhang_stephens"]
        for L in sizes
    ])
    ne_sizes, ne_fraction = matched_ne_ess(TABLE)

    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "axes.titlesize": 8.9,
            "legend.fontsize": 7.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "pdf.fonttype": 42,
        }
    )
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.75))

    ax_a.plot(sizes[:-1], snf_fraction[:-1], color=BLUE, lw=1.25, zorder=2)
    ax_a.scatter(sizes[:-1], snf_fraction[:-1], color=BLUE, marker="o", s=20, label=r"SNF primary ($L\leq96$)", zorder=4)
    ax_a.scatter(sizes[-1], snf_fraction[-1], facecolor="white", edgecolor=BLUE, marker="o", s=24, linewidth=1.0, label=r"SNF $L=128$ sensitivity", zorder=5)
    ax_a.plot(ne_sizes[:-1], ne_fraction[:-1], color=ORANGE, lw=1.0, ls=(0, (4, 2)), zorder=2)
    ax_a.scatter(ne_sizes[:-1], ne_fraction[:-1], color=ORANGE, marker="s", s=20, linewidth=1.0, label="matched NE-MCMC", zorder=4)
    limit = 5.0e-4
    ax_a.scatter(ne_sizes[-1], limit, facecolor="white", edgecolor=ORANGE, marker="v", s=24, linewidth=1.0, zorder=5)
    ax_a.annotate("", xy=(ne_sizes[-1], 2.8e-4), xytext=(ne_sizes[-1], limit), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=0.9))
    ax_a.text(0.97, 0.93, r"NE-MCMC $L=128$: ESS/$N<5\times10^{-4}$", transform=ax_a.transAxes, ha="right", va="top", color=GREY, fontsize=6.8)
    ax_a.set_xscale("log", base=2)
    ax_a.set_yscale("log")
    ax_a.set_xlim(13.5, 150)
    ax_a.set_ylim(2.2e-4, 1.35)
    ax_a.set_xticks(sizes)
    ax_a.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_a.set_xlabel(r"linear size $L$")
    ax_a.set_ylabel(r"importance-sampling ESS fraction")
    ax_a.grid(which="both", color="#D8DEE8", lw=0.45, alpha=0.65)
    ax_a.legend(frameon=False, loc="lower left", handletextpad=0.4)
    tag(ax_a, "(a)")

    ax_b.axhspan(0.0, 0.5, color="#DCE8F6", alpha=0.55, zorder=0)
    ax_b.axhspan(0.7, 1.05, color="#F7E3DE", alpha=0.65, zorder=0)
    ax_b.axhline(0.5, color=GREY, lw=0.8, ls=":")
    ax_b.axhline(0.7, color=RED, lw=0.9, ls=(0, (4, 2)), label=r"warning threshold $\widehat{k}=0.7$")
    ax_b.plot(sizes[:-1], psis_k[:-1], color=BLUE, lw=1.25, zorder=2)
    ax_b.scatter(sizes[:-1], psis_k[:-1], color=BLUE, marker="o", s=20, label=r"primary ($L\leq96$)", zorder=4)
    ax_b.scatter(sizes[-1], psis_k[-1], facecolor="white", edgecolor=BLUE, marker="o", s=24, linewidth=1.0, label=r"$L=128$ sensitivity", zorder=5)
    ax_b.annotate(r"$0.772$", xy=(sizes[-1], psis_k[-1]), xytext=(-8, 8), textcoords="offset points", ha="right", va="bottom", color=BLUE, fontsize=7.0)
    ax_b.set_xscale("log", base=2)
    ax_b.set_xlim(13.5, 150)
    ax_b.set_ylim(-0.03, 0.86)
    ax_b.set_xticks(sizes)
    ax_b.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_b.set_xlabel(r"linear size $L$")
    ax_b.set_ylabel(r"PSIS tail shape $\widehat{k}$")
    ax_b.grid(which="major", color="#D8DEE8", lw=0.45, alpha=0.65)
    ax_b.legend(frameon=False, loc="upper left")
    tag(ax_b, "(b)")

    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.19, top=0.94, wspace=0.30)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=280)
    plt.close(fig)
    print(f"WROTE {OUT_PDF}")
    print(f"WROTE {OUT_PNG}")


if __name__ == "__main__":
    main()
