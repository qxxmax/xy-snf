from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ADIR = DATA / "analysis_multichannel_eta_20260730"
ERROR = DATA / "analysis_error_vs_n_20260802" / "error_vs_n_L64.json"
UREF = DATA / "analysis_upsilon_ref_20260816" / "upsilon_snf_vs_ref_20260813.json"
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
PURPLE = "#7B3294"
RED = "#D55E00"
GREY = "#686868"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def value_error(token: str) -> tuple[float, float]:
    match = re.fullmatch(r"\s*([+-]?\d+(?:\.\d+)?)\((\d+)\)\s*", token)
    if not match:
        raise ValueError(token)
    value, digits = match.groups()
    decimals = len(value.split(".", 1)[1]) if "." in value else 0
    return float(value), int(digits) * 10.0 ** (-decimals)


def references() -> dict[str, np.ndarray]:
    kinds = {16: "Wolff", 32: "Wolff", 64: "local+OR", 128: "local+OR"}
    rows = []
    for L in kinds:
        found = set()
        for line in (ROOT / f"table_physics_L{L}.tex").read_text(encoding="utf-8").splitlines():
            parts = [part.strip() for part in line.split("&")]
            if len(parts) >= 8 and parts[0] == str(L) and parts[2] == "1.12" and parts[4] == "MC-ref":
                found.add(value_error(parts[6]))
        if len(found) != 1:
            raise RuntimeError(f"unexpected reference rows for L={L}: {found}")
        mag, err = found.pop()
        rows.append((L, mag, err, kinds[L]))
    return {
        "L": np.asarray([row[0] for row in rows], dtype=float),
        "mag": np.asarray([row[1] for row in rows]),
        "err": np.asarray([row[2] for row in rows]),
        "kind": np.asarray([row[3] for row in rows]),
    }


def fit_curve(coef: list[float], x: np.ndarray, fixed: bool = False) -> np.ndarray:
    lx = np.log(x)
    if fixed:
        return np.exp(coef[0] - 0.125 * lx + coef[1] * np.log(lx))
    return np.exp(coef[0] + coef[1] * lx + coef[2] * np.log(lx))


def tag(ax: plt.Axes, text: str) -> None:
    ax.text(-0.14, 1.06, text, transform=ax.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="top")


def paren(value: float, error: float, decimals: int) -> str:
    digits = int(round(error * 10**decimals))
    return f"{value:.{decimals}f}({digits})"


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 7.8,
            "axes.labelsize": 8.3,
            "axes.titlesize": 8.7,
            "legend.fontsize": 6.7,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "pdf.fonttype": 42,
        }
    )


def plot_error(ax: plt.Axes, error: dict, field: str, ylabel: str, panel: str, legend: bool) -> None:
    for method, color, marker, label in [("SNF", BLUE, "o", "SNF"), ("NE", ORANGE, "s", "NE-MCMC")]:
        rows = error["results"][method]
        ax.plot(
            [row["N"] for row in rows],
            [row[field] for row in rows],
            color=color,
            marker=marker,
            ms=3.2,
            lw=1.2,
            label=label,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"generated trajectories $N$")
    ax.set_ylabel(ylabel)
    ax.grid(which="both", color="#D8DEE8", lw=0.45, alpha=0.65)
    if legend:
        ax.legend(frameon=False, loc="upper right")
    final_n = error["results"]["SNF"][-1]["N"]
    ratio = error["results"]["NE"][-1][field] / error["results"]["SNF"][-1][field]
    ax.text(0.04, 0.06, rf"$N={final_n}$: NE-MCMC/SNF $={ratio:.2f}\times$", transform=ax.transAxes, ha="left", va="bottom", fontsize=6.5, color=GREY)
    tag(ax, panel)


def plot_helicity(ax: plt.Axes, robust: dict, channels: dict, uref: dict | None, panel: str | None) -> None:
    sizes = np.asarray([16, 32, 48, 64, 96, 128.0])
    per_l = channels["per_L"]
    ups = np.asarray([per_l[str(int(L))]["upsilon"] for L in sizes])
    ups_err = np.asarray([per_l[str(int(L))]["upsilon_err"] for L in sizes])
    wm = robust["weber_minnhagen"]["no128"]
    if uref is not None:
        ref_L = np.asarray([row["L"] for row in uref["rows"]], dtype=float)
        ref_u = np.asarray([row["ref"] for row in uref["rows"]])
        ref_e = np.asarray([row["ref_err"] for row in uref["rows"]])
        ax.errorbar(
            ref_L,
            ref_u,
            yerr=ref_e,
            color=GREY,
            marker="s",
            mfc="white",
            ms=5.0,
            lw=0,
            capsize=1.6,
            zorder=2,
            label="chain-aware ref",
        )
    ax.errorbar(sizes[:-1], ups[:-1], yerr=ups_err[:-1], color=PURPLE, marker="o", ms=4.0, lw=0, capsize=2.0, zorder=3, label=r"SNF primary ($L\leq96$)")
    ax.errorbar(sizes[-1], ups[-1], yerr=ups_err[-1], color=PURPLE, marker="o", mfc="white", mew=1.1, ms=4.6, lw=0, capsize=2.0, zorder=3, label=r"$L=128$ sensitivity")
    grid = np.geomspace(14.5, 145, 400)
    curve = wm["Upsilon_inf"] * (1.0 + 1.0 / (2.0 * np.log(grid) + wm["C"]))
    ax.plot(grid, curve, color=PURPLE, lw=1.4, label="Weber--Minnhagen fit")
    ax.axhline(2.0 / (np.pi * 1.12), color=RED, lw=1.05, ls=(0, (4, 2)), label=r"$2T/\pi$")
    ax.set_xscale("log", base=2)
    ax.set_xlim(13.5, 151)
    ax.set_ylim(0.557, 0.657)
    ax.set_xticks(sizes)
    ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_xlabel(r"linear size $L$")
    ax.set_ylabel(r"helicity modulus $\Upsilon(L)$")
    ax.grid(which="major", color="#D8DEE8", lw=0.45, alpha=0.65)
    ax.legend(frameon=False, loc="upper right", fontsize=6.2, handletextpad=0.35)
    upsilon_label = paren(wm["Upsilon_inf"], wm["Upsilon_inf_err"], 4)
    eta_label = paren(wm["eta_sw"], wm["eta_sw_err"], 5)
    ax.text(
        0.045,
        0.055,
        rf"$\Upsilon_\infty={upsilon_label}$" + "\n" + rf"$\eta_\Upsilon={eta_label}$" + "\n" + rf"$R_{{\rm KN}}={wm['KN_ratio']:.5f}$" + "\n" + rf"$\chi^2/\mathrm{{dof}}={wm['chi2_dof']:.2f}$",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.2,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.84, "pad": 1.4},
    )
    if panel:
        tag(ax, panel)


def plot_magnetization(ax: plt.Axes, robust: dict, primary: dict, ref: dict) -> None:
    d = robust["data"]
    sizes = np.asarray([16, 32, 48, 64, 96, 128.0])
    mag = np.asarray([d[str(int(L))]["mag"] for L in sizes])
    mag_err = np.asarray([d[str(int(L))]["mag_err"] for L in sizes])
    ax.errorbar(sizes[:-1], mag[:-1], yerr=mag_err[:-1], color=BLUE, marker="o", ms=4.1, lw=0, capsize=2.0, label=r"SNF primary ($L\leq96$)")
    ax.errorbar(sizes[-1], mag[-1], yerr=mag_err[-1], color=BLUE, marker="o", mfc="white", mew=1.1, ms=4.7, lw=0, capsize=2.0, label=r"$L=128$ sensitivity")
    for kind, color, marker, label in [("Wolff", GREEN, "*", "Wolff-cluster reference"), ("local+OR", GREY, "s", "Metropolis--overrelaxation reference")]:
        mask = ref["kind"] == kind
        ax.errorbar(ref["L"][mask], ref["mag"][mask], yerr=ref["err"][mask], color=color, marker=marker, mfc="white" if marker == "s" else color, ms=6.0, lw=0, capsize=2.0, label=label)
    grid = np.geomspace(14.5, 145, 400)
    eta_label = paren(primary["free"]["eta"], primary["free"]["eta_err_cov"], 4)
    ax.plot(grid, fit_curve(primary["free"]["coef"], grid), color=BLUE, lw=1.35, label=rf"free $\eta={eta_label}$")
    ax.plot(grid, fit_curve(primary["fixed_quarter"]["coef"], grid, fixed=True), color=RED, lw=1.1, ls=(0, (4, 2)), label=r"fixed $\eta=1/4$")
    ax.set_xscale("log", base=2)
    ax.set_xlim(13.5, 151)
    ax.set_ylim(0.545, 0.738)
    ax.set_xticks(sizes)
    ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_xlabel(r"linear size $L$")
    ax.set_ylabel(r"$\langle|m|\rangle$")
    ax.grid(which="major", color="#D8DEE8", lw=0.45, alpha=0.65)
    ax.legend(frameon=False, ncol=2, columnspacing=0.8, handletextpad=0.4, loc="lower left")
    ax.text(0.98, 0.96, rf"$\mathrm{{corr}}(\eta,c)={primary['free']['eta_c_corr']:.3f}$", transform=ax.transAxes, ha="right", va="top", fontsize=7.2, color=GREY)


def main() -> None:
    error = load(ERROR)
    robust = load(ADIR / "channel_robustness_current.json")
    primary = load(ADIR / "primary_no128_bootstrap.json")
    channels = load(ADIR / "eta_channels.json")
    uref = load(UREF)
    ref = references()
    style()

    fig = plt.figure(figsize=(7.2, 3.95))
    gs = fig.add_gridspec(2, 2, width_ratios=(1.0, 1.55), hspace=0.48, wspace=0.32)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[:, 1])
    plot_error(ax_a, error, "mag_se", r"bootstrap s.e. of $\langle|m|\rangle$", "(a)", True)
    plot_error(ax_b, error, "chi_se", r"bootstrap s.e. of $\chi$", "(b)", False)
    plot_helicity(ax_c, robust, channels, uref, "(c)")
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.12, top=0.96)
    fig.savefig(ROOT / "fig_stiffness.pdf", bbox_inches="tight", pad_inches=0.035)
    fig.savefig(ROOT / "fig_stiffness.png", dpi=280, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 3.65))
    plot_magnetization(ax, robust, primary, ref)
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.13, top=0.97)
    fig.savefig(ROOT / "fig_app_mag.pdf", bbox_inches="tight", pad_inches=0.035)
    fig.savefig(ROOT / "fig_app_mag.png", dpi=280, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    print("WROTE fig_stiffness.pdf/png")
    print("WROTE fig_app_mag.pdf/png")


if __name__ == "__main__":
    main()
