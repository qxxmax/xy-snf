import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("XY_SNF_ROOT", ".")) / "analysis_submission_closure_20260809/free_energy_ti_audit.json"


def main():
    result = json.loads(SOURCE.read_text(encoding="utf-8"))
    curve = result["curve"]
    beta = np.array([x["beta"] for x in curve])
    ef = np.array([x["forward_energy"] for x in curve])
    er = np.array([x["reverse_energy"] for x in curve])
    esf = np.array([x["forward_se"] for x in curve])
    esr = np.array([x["reverse_se"] for x in curve])
    ti = result["thermodynamic_integration"]["combined"]
    tie = result["thermodynamic_integration"]["total_error"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    axes[0].plot(beta, ef, color="#2A6F9E", label="increasing $\\beta$")
    axes[0].fill_between(beta, ef - esf, ef + esf, color="#2A6F9E", alpha=0.2)
    axes[0].plot(beta, er, color="#B65C45", label="decreasing $\\beta$")
    axes[0].fill_between(beta, er - esr, er + esr, color="#B65C45", alpha=0.2)
    axes[0].set_xlabel("$\\beta$")
    axes[0].set_ylabel("$\\langle E\\rangle/V$")
    axes[0].text(0.02, 0.96, "(a)", transform=axes[0].transAxes, va="top", fontsize=9, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.2)
    vals = np.array([result["jarzynski"]["ne"]["estimate"], result["jarzynski"]["snf"]["estimate"]]) - ti
    method_err = np.array([result["jarzynski"]["ne"]["bootstrap"]["sd"], result["jarzynski"]["snf"]["bootstrap"]["sd"]])
    errs = np.sqrt(tie * tie + method_err * method_err)
    axes[1].errorbar(range(2), vals, yerr=errs, fmt="o", capsize=3, color="#2A6F9E")
    axes[1].axhline(0, color="0.25", lw=0.8)
    axes[1].set_xticks(range(2), ["NE", "SNF"])
    axes[1].set_ylabel("$\\Delta F-\\Delta F_{\\rm TI}$")
    axes[1].text(0.02, 0.96, "(b)", transform=axes[1].transAxes, va="top", fontsize=9, fontweight="bold")
    axes[1].grid(alpha=0.2)
    for i, (value, error) in enumerate(zip(vals, errs)):
        axes[1].annotate(f"$|z|={abs(value / error):.2f}$", (i, value), xytext=(7 if i == 0 else -58, -2), textcoords="offset points", fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "fig_app_free_energy.pdf")
    fig.savefig(ROOT / "fig_app_free_energy.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
