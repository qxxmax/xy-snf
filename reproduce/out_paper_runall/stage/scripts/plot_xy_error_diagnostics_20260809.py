import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def block_error(series, n_block):
    values = np.asarray(series, dtype=np.float64).mean(1)
    block_size = len(values) // n_block
    blocks = values[:block_size * n_block].reshape(n_block, block_size).mean(1)
    return float(blocks.std(ddof=1) / np.sqrt(n_block))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    observables = ["energy", "mag", "chi", "cv", "vortex"]
    labels = {"energy": r"$E/V$", "mag": r"$|m|$", "chi": r"$\chi$", "cv": r"$C_V$", "vortex": r"$\rho_v$"}
    colors = dict(zip(observables, ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]))
    selected = {}
    for L in [16, 32, 64, 128]:
        cells = json.loads((args.source / f"eval_physics_L{L}.json").read_text(encoding="utf-8"))["cells"]
        key, cell = max(cells.items(), key=lambda item: item[1]["SNF"]["ESS_frac"])
        selected[L] = {"key": key, "cell": cell}

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.5,
        "legend.fontsize": 6.8,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.15,
        "lines.markersize": 3.7,
    })
    sizes = sorted(selected)
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.0))
    for observable in observables:
        snf = [selected[L]["cell"]["SNF"][observable + "_err"] for L in sizes]
        ne = [selected[L]["cell"]["NE"][observable + "_err"] for L in sizes]
        axes[0].plot(sizes, snf, "o-", color=colors[observable], label=labels[observable])
        axes[0].plot(sizes, ne, "s--", color=colors[observable], alpha=0.62)
        ratio = np.asarray(snf) / np.maximum(np.asarray(ne), 1e-30)
        axes[1].plot(sizes, ratio, "o-", color=colors[observable], label=labels[observable])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("bootstrap standard error")
    axes[0].text(-0.08, 1.03, "(a)", transform=axes[0].transAxes, ha="left", va="bottom", fontweight="bold")
    axes[0].text(0.03, 0.04, "solid: SNF\ndashed: NE-MCMC", transform=axes[0].transAxes, fontsize=6.7)
    axes[1].axhline(1.0, color="0.25", linestyle="--", linewidth=0.9)
    axes[1].set_ylabel(r"$R_O=\sigma_O^{\rm SNF}/\sigma_O^{\rm NE}$")
    axes[1].text(-0.08, 1.03, "(b)", transform=axes[1].transAxes, ha="left", va="bottom", fontweight="bold")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes)
        ax.set_xticklabels(sizes)
        ax.set_xlabel(r"$L$")
        ax.grid(alpha=0.22, which="both")
    axes[1].legend(ncol=2, frameon=False, loc="upper left")
    fig.tight_layout(pad=0.6, w_pad=1.0)
    fig.savefig(args.output / "fig_app_errors.pdf", bbox_inches="tight")
    fig.savefig(args.output / "fig_app_errors.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    diag = {}
    for path in sorted(args.source.glob("diag_paired_L*.npz")):
        data = np.load(path)
        diag[int(data["L"])] = data
    if not diag:
        return
    L = max(diag)
    data = diag[L]
    n_blocks = [4, 8, 16, 32, 64]
    fig, ax = plt.subplots(figsize=(3.25, 3.0))
    for method, color, marker in [("NE", "#D55E00", "s"), ("SNF", "#0072B2", "o")]:
        ax.plot(n_blocks, [block_error(data[f"{method}_mag"], n) for n in n_blocks], marker + "-", color=color, label=method)
    ax.set_xlabel("number of blocks")
    ax.set_ylabel(r"block standard error of $|m|$")
    ax.text(-0.08, 1.03, "(c)", transform=ax.transAxes, ha="left", va="bottom", fontweight="bold")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout(pad=0.6)
    fig.savefig(args.output / "fig_app_block.pdf", bbox_inches="tight")
    fig.savefig(args.output / "fig_app_block.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    provenance = {
        "selection_rule": "highest SNF ESS fraction in each screening-grid volume",
        "error_ratio": "sigma_SNF/sigma_NE",
        "selected_cells": {
            str(L): {
                "cell": selected[L]["key"],
                "beta_target": selected[L]["cell"]["beta_tar"],
                "gap": selected[L]["cell"]["gap"],
                "N": selected[L]["cell"]["SNF"]["N_samples"],
                "SNF_ESS_fraction": selected[L]["cell"]["SNF"]["ESS_frac"],
                "NE_ESS_fraction": selected[L]["cell"]["NE"]["ESS_frac"],
            }
            for L in sizes
        },
        "block_diagnostic": {"L": L, "number_of_blocks": n_blocks},
    }
    provenance_path = args.output / "error_diagnostics_20260809.json"
    if not provenance_path.exists():
        provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
