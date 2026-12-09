#!/usr/bin/env python3
"""Regenerate the unified main-text and appendix figures.

The performance panels are read directly from ``table_perf.tex``. The
fixed-budget critical-scaling and susceptibility panels are read directly from
``table_eta.tex``. No simulation output is generated or modified here.
"""
from __future__ import annotations

import re
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(os.environ.get("XY_SNF_ROOT", ".")) / "reproduce/out_paper_runall/stage"

SNF_BLUE = "#0072B2"
SNF_FILL = "#E7F3F8"
NE_GRAY = "#777777"
COMMON_EDGE = "#555555"
COMMON_FILL = "#F2F2F2"
REFERENCE = "#333333"
GRID = "#D8D8D8"


def configure_style() -> None:
    """Use a single REVTeX-compatible visual grammar."""

    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
            "mathtext.fontset": "cm",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "legend.fontsize": 7.5,
            "lines.linewidth": 1.25,
            "lines.markersize": 5.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "savefig.facecolor": "white",
        }
    )


def parse_performance_table(path: Path):
    rows = []
    pattern = re.compile(
        r"^(?P<L>\d*)\s*&\s*(?P<b0>[\d.]*)\s*&\s*(?P<bt>[\d.]*)\s*&\s*(?P<db>[\d.]*)\s*&\s*"
        r"(?P<method>NE-MCMC|SNF)\s*&\s*(?P<ess>[\d.]+)\s*&\s*(?P<var>[\d.]+)"
    )
    current = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        match = pattern.match(line)
        if not match:
            continue
        data = match.groupdict()
        if data["L"].strip():
            current = {
                "L": int(data["L"]),
                "b0": float(data["b0"]),
                "bt": float(data["bt"]),
                "db": float(data["db"]),
            }
        row = dict(current)
        row.update(
            method=data["method"],
            ess=float(data["ess"]),
            var=float(data["var"]),
        )
        rows.append(row)

    paired = []
    for i in range(0, len(rows), 2):
        first, second = rows[i], rows[i + 1]
        if first["method"] != "NE-MCMC" or second["method"] != "SNF":
            raise ValueError(f"Unexpected row ordering at pair {i // 2}")
        paired.append(
            {
                "L": first["L"],
                "b0": first["b0"],
                "bt": first["bt"],
                "db": first["db"],
                "ess_ne": first["ess"],
                "ess_snf": second["ess"],
                "var_ne": first["var"],
                "var_snf": second["var"],
            }
        )
    if len(paired) != 25:
        raise ValueError(f"Expected 25 performance cells, found {len(paired)}")
    return paired


def parse_tex_number(token: str):
    token = token.strip().replace(r"\\", "")
    match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)(?:\((\d+)\))?", token)
    if not match:
        raise ValueError(f"Cannot parse TeX number: {token!r}")
    value_text, uncertainty_text = match.groups()
    value = float(value_text)
    if uncertainty_text is None:
        return value, None
    decimals = len(value_text.split(".", 1)[1]) if "." in value_text else 0
    uncertainty = int(uncertainty_text) * 10.0 ** (-decimals)
    return value, uncertainty


def parse_eta_table(path: Path):
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        parts = [part.strip() for part in raw.split("&")]
        if len(parts) != 7 or not parts[0].isdigit():
            continue
        parts[-1] = parts[-1].replace(r"\\", "").strip()
        chi_snf, chi_snf_err = parse_tex_number(parts[1])
        mag_snf, mag_snf_err = parse_tex_number(parts[2])
        ess_snf, _ = parse_tex_number(parts[3])
        chi_ne, chi_ne_err = parse_tex_number(parts[4])
        mag_ne, mag_ne_err = parse_tex_number(parts[5])
        ess_ne, _ = parse_tex_number(parts[6])
        rows.append(
            {
                "L": int(parts[0]),
                "chi_snf": chi_snf,
                "chi_snf_err": chi_snf_err,
                "mag_snf": mag_snf,
                "mag_snf_err": mag_snf_err,
                "ess_snf": ess_snf,
                "chi_ne": chi_ne,
                "chi_ne_err": chi_ne_err,
                "mag_ne": mag_ne,
                "mag_ne_err": mag_ne_err,
                "ess_ne": ess_ne,
            }
        )
    if [row["L"] for row in rows] != [16, 32, 64, 128]:
        raise ValueError(f"Unexpected finite-size rows: {[row['L'] for row in rows]}")
    return rows


def rounded_box(
    ax,
    xy,
    width,
    height,
    text,
    *,
    facecolor="white",
    edgecolor=COMMON_EDGE,
    linewidth=0.9,
    fontsize=8.5,
):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.010,rounding_size=0.012",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
    )
    return patch


def arrow(ax, x0, y0, x1, y1, *, color=COMMON_EDGE, linewidth=0.9):
    patch = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>",
        mutation_scale=8.5,
        linewidth=linewidth,
        color=color,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(patch)
    return patch


def make_method_figure():
    fig, ax = plt.subplots(figsize=(7.15, 2.35))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.56,
        0.94,
        r"same $\beta$ schedule \qquad same $K_l$ \qquad same stochastic-sweep budget",
        ha="center",
        va="center",
        fontsize=8.2,
        color=REFERENCE,
    )

    h = 0.115
    y_ne = 0.66
    y_snf = 0.42
    y_ne_mid = y_ne + h / 2
    y_snf_mid = y_snf + h / 2

    ax.text(
        0.02,
        y_ne_mid,
        r"\textbf{NE-MCMC}",
        ha="left",
        va="center",
        color=NE_GRAY,
        fontsize=9.0,
    )
    ax.text(
        0.02,
        y_snf_mid,
        r"\textbf{$O(2)$-SNF}",
        ha="left",
        va="center",
        color=SNF_BLUE,
        fontsize=9.0,
    )

    for y in (y_ne, y_snf):
        rounded_box(ax, (0.16, y), 0.085, h, r"$p_{\beta_0}$")
        rounded_box(ax, (0.81, y), 0.075, h, r"$x_{n_{\rm step}}$")

    rounded_box(
        ax, (0.35, y_ne), 0.075, h, r"$K_1$", facecolor=COMMON_FILL
    )
    ax.text(0.515, y_ne_mid, r"$\cdots$", ha="center", va="center", fontsize=11)
    rounded_box(
        ax, (0.64, y_ne), 0.075, h, r"$K_{n_{\rm step}}$", facecolor=COMMON_FILL
    )
    arrow(ax, 0.245, y_ne_mid, 0.35, y_ne_mid)
    arrow(ax, 0.425, y_ne_mid, 0.49, y_ne_mid)
    arrow(ax, 0.54, y_ne_mid, 0.64, y_ne_mid)
    arrow(ax, 0.715, y_ne_mid, 0.81, y_ne_mid)

    rounded_box(
        ax,
        (0.295, y_snf),
        0.055,
        h,
        r"$g_1$",
        facecolor=SNF_FILL,
        edgecolor=SNF_BLUE,
        linewidth=1.1,
    )
    rounded_box(
        ax, (0.395, y_snf), 0.06, h, r"$K_1$", facecolor=COMMON_FILL
    )
    ax.text(0.525, y_snf_mid, r"$\cdots$", ha="center", va="center", fontsize=11)
    rounded_box(
        ax,
        (0.59, y_snf),
        0.055,
        h,
        r"$g_{n_{\rm step}}$",
        facecolor=SNF_FILL,
        edgecolor=SNF_BLUE,
        linewidth=1.1,
    )
    rounded_box(
        ax, (0.69, y_snf), 0.06, h, r"$K_{n_{\rm step}}$", facecolor=COMMON_FILL
    )
    arrow(ax, 0.245, y_snf_mid, 0.295, y_snf_mid)
    arrow(ax, 0.35, y_snf_mid, 0.395, y_snf_mid)
    arrow(ax, 0.455, y_snf_mid, 0.495, y_snf_mid)
    arrow(ax, 0.55, y_snf_mid, 0.59, y_snf_mid)
    arrow(ax, 0.645, y_snf_mid, 0.69, y_snf_mid)
    arrow(ax, 0.75, y_snf_mid, 0.81, y_snf_mid)

    ax.text(
        0.93,
        y_ne_mid,
        r"$w=e^{-W}$",
        ha="center",
        va="center",
        fontsize=8.5,
        color=NE_GRAY,
    )
    ax.text(
        0.93,
        y_snf_mid,
        r"$w=e^{-W_{\rm SNF}}$",
        ha="center",
        va="center",
        fontsize=8.5,
        color=SNF_BLUE,
    )
    ax.text(
        0.53,
        0.315,
        r"$g_l$: learned, invertible, $O(2)$-equivariant; analytic $\log J_l$",
        ha="center",
        va="center",
        fontsize=8.1,
        color=REFERENCE,
    )

    y_chain = 0.105
    chain_x = (0.19, 0.50, 0.81)
    chain_text = (
        r"smaller work fluctuations",
        r"higher ESS",
        r"BKT finite-size analysis",
    )
    for x, label in zip(chain_x, chain_text):
        ax.text(
            x,
            y_chain,
            label,
            ha="center",
            va="center",
            color=SNF_BLUE,
            fontsize=8.5,
            fontweight="bold",
        )
    arrow(ax, 0.315, y_chain, 0.405, y_chain, color=SNF_BLUE, linewidth=1.0)
    arrow(ax, 0.585, y_chain, 0.68, y_chain, color=SNF_BLUE, linewidth=1.0)

    fig.savefig(ROOT / "fig_main_method.pdf")
    fig.savefig(ROOT / "fig_main_method.png", dpi=160)
    plt.close(fig)


def style_log_panel(ax):
    ax.grid(True, which="major", color=GRID, linewidth=0.45, alpha=0.55)
    ax.grid(False, which="minor")
    ax.set_axisbelow(True)
    ax.set_box_aspect(1.0)


def make_performance_figure(rows):
    markers = {16: "o", 32: "s", 64: "^", 128: "D"}
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.90))

    ax = axes[0]
    for lattice_size, marker in markers.items():
        subset = [row for row in rows if row["L"] == lattice_size]
        ax.scatter(
            [row["var_ne"] for row in subset],
            [row["var_snf"] for row in subset],
            marker=marker,
            s=31,
            facecolor=SNF_BLUE,
            edgecolor="white",
            linewidth=0.55,
            alpha=0.92,
            zorder=3,
        )
    lo = min(min(row["var_ne"], row["var_snf"]) for row in rows) * 0.72
    hi = max(max(row["var_ne"], row["var_snf"]) for row in rows) * 1.30
    ax.plot([lo, hi], [lo, hi], "--", color=REFERENCE, linewidth=0.9, zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"$\operatorname{var}(W)_{\mathrm{NE\!-\!MCMC}}$")
    ax.set_ylabel(r"$\operatorname{var}(W)_{\rm SNF}$")
    ax.text(
        0.04,
        0.96,
        r"\textbf{(a)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
    )
    ax.text(
        0.05,
        0.86,
        r"25/25 cells below equality",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.3,
    )
    style_log_panel(ax)

    ax = axes[1]
    for lattice_size, marker in markers.items():
        subset = [row for row in rows if row["L"] == lattice_size]
        ax.scatter(
            [row["ess_ne"] for row in subset],
            [row["ess_snf"] for row in subset],
            marker=marker,
            s=31,
            facecolor=SNF_BLUE,
            edgecolor="white",
            linewidth=0.55,
            alpha=0.92,
            zorder=3,
        )
    lo = min(min(row["ess_ne"], row["ess_snf"]) for row in rows) * 0.52
    hi = max(max(row["ess_ne"], row["ess_snf"]) for row in rows) * 1.24
    ax.plot([lo, hi], [lo, hi], "--", color=REFERENCE, linewidth=0.9, zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"$\mathrm{ESS}_{\rm frac}^{\mathrm{NE\!-\!MCMC}}$")
    ax.set_ylabel(r"$\mathrm{ESS}_{\rm frac}^{\rm SNF}$")
    ax.text(
        0.04,
        0.96,
        r"\textbf{(b)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
    )
    ax.text(
        0.05,
        0.08,
        r"25/25 cells on or above equality",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.3,
    )
    style_log_panel(ax)

    handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            linestyle="",
            markerfacecolor=SNF_BLUE,
            markeredgecolor="white",
            markeredgewidth=0.55,
            markersize=5.8,
            label=rf"$L={lattice_size}$",
        )
        for lattice_size, marker in markers.items()
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=False,
        columnspacing=1.5,
        handletextpad=0.45,
    )
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.20, top=0.82, wspace=0.31)
    fig.savefig(ROOT / "fig_main_performance.pdf")
    fig.savefig(ROOT / "fig_main_performance.png", dpi=160)
    plt.close(fig)


def fit_log_corrected_amplitude(L, magnetization, error, eta):
    """Fit log(A) and c for a fixed eta using the published table values."""

    x = np.column_stack([np.ones_like(L), np.log(np.log(L))])
    y = np.log(magnetization) + 0.5 * eta * np.log(L)
    sigma = error / magnetization
    weight = np.diag(1.0 / sigma**2)
    covariance = np.linalg.inv(x.T @ weight @ x)
    parameters = covariance @ x.T @ weight @ y
    return parameters[0], parameters[1]


def magnetization_curve(L, log_amplitude, log_power, eta):
    return np.exp(log_amplitude) * L ** (-0.5 * eta) * np.log(L) ** log_power


def make_critical_scaling_figure(rows):
    L = np.array([row["L"] for row in rows], dtype=float)
    ess_snf = np.array([row["ess_snf"] for row in rows], dtype=float)
    ess_ne = np.array([row["ess_ne"] for row in rows], dtype=float)
    mag_snf = np.array([row["mag_snf"] for row in rows], dtype=float)
    mag_snf_err = np.array([row["mag_snf_err"] for row in rows], dtype=float)
    mag_ne = np.array([row["mag_ne"] for row in rows], dtype=float)
    mag_ne_err = np.array([row["mag_ne_err"] for row in rows], dtype=float)

    reported_eta = 0.236
    fixed_eta = 0.25
    log_a_fit, c_fit = fit_log_corrected_amplitude(
        L, mag_snf, mag_snf_err, reported_eta
    )
    log_a_fixed, c_fixed = fit_log_corrected_amplitude(
        L, mag_snf, mag_snf_err, fixed_eta
    )
    L_curve = np.geomspace(L.min(), L.max(), 240)

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.92))

    ax = axes[0]
    ax.plot(
        L,
        ess_snf,
        "-o",
        color=SNF_BLUE,
        markerfacecolor=SNF_BLUE,
        markeredgecolor="white",
        markeredgewidth=0.65,
        label="SNF",
        zorder=3,
    )
    positive_ne = ess_ne > 0
    ax.plot(
        L[positive_ne],
        ess_ne[positive_ne],
        "--s",
        color=NE_GRAY,
        markerfacecolor="white",
        markeredgecolor=NE_GRAY,
        markeredgewidth=0.9,
        label="NE-MCMC",
        zorder=2,
    )

    ne_upper_limit = 5.0e-4
    if ess_ne[-1] <= 0:
        ax.scatter(
            [L[-1]],
            [ne_upper_limit],
            marker="v",
            s=33,
            facecolor="white",
            edgecolor=NE_GRAY,
            linewidth=0.9,
            zorder=3,
        )
        ax.annotate(
            r"$<5\times10^{-4}$",
            xy=(L[-1], ne_upper_limit),
            xytext=(-4, 8),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=7.0,
            color=NE_GRAY,
        )

    annotation_offsets = [(4, -12), (3, 7), (3, 7), (-3, 7)]
    annotation_align = ["left", "left", "left", "right"]
    for x, y, offset, align in zip(
        L, ess_snf, annotation_offsets, annotation_align
    ):
        ax.annotate(
            f"{y:.3f}",
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            ha=align,
            va="bottom",
            fontsize=7.0,
            color=SNF_BLUE,
        )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(L, labels=[str(int(value)) for value in L])
    ax.set_xlim(14.5, 142)
    ax.set_ylim(2.8e-4, 1.35)
    ax.set_xlabel(r"$L$")
    ax.set_ylabel(r"$\mathrm{ESS}_{\rm frac}$")
    ax.text(
        0.04,
        0.96,
        r"\textbf{(a)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
    )
    ax.text(
        0.05,
        0.06,
        r"same $N=10^5$ trajectory budget",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.1,
        color=REFERENCE,
    )
    ax.legend(loc="upper right", frameon=False, handlelength=1.7)
    style_log_panel(ax)

    ax = axes[1]
    snf_points = ax.errorbar(
        L,
        mag_snf,
        yerr=mag_snf_err,
        fmt="o",
        color=SNF_BLUE,
        markerfacecolor=SNF_BLUE,
        markeredgecolor="white",
        markeredgewidth=0.65,
        capsize=2.0,
        elinewidth=0.9,
        label="SNF",
        zorder=4,
    )
    ne_points = ax.errorbar(
        L,
        mag_ne,
        yerr=mag_ne_err,
        fmt="s",
        color=NE_GRAY,
        markerfacecolor="white",
        markeredgecolor=NE_GRAY,
        markeredgewidth=0.85,
        capsize=2.0,
        elinewidth=0.8,
        alpha=0.65,
        label="NE-MCMC",
        zorder=3,
    )
    fit_line = ax.plot(
        L_curve,
        magnetization_curve(L_curve, log_a_fit, c_fit, reported_eta),
        "-",
        color=SNF_BLUE,
        linewidth=1.3,
        label=r"log-corrected fit",
        zorder=2,
    )[0]
    fixed_line = ax.plot(
        L_curve,
        magnetization_curve(L_curve, log_a_fixed, c_fixed, fixed_eta),
        "--",
        color=REFERENCE,
        linewidth=1.0,
        label=r"fixed $\eta=1/4$",
        zorder=1,
    )[0]

    ax.set_xscale("log", base=2)
    ax.set_xticks(L, labels=[str(int(value)) for value in L])
    ax.set_xlim(14.5, 142)
    ax.set_ylim(0.525, 0.735)
    ax.set_xlabel(r"$L$")
    ax.set_ylabel(r"$\langle |m| \rangle$")
    ax.text(
        0.04,
        0.96,
        r"\textbf{(b)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
    )
    ax.text(
        0.05,
        0.08,
        r"$\eta=0.236(10)$",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.5,
        color=SNF_BLUE,
    )
    ax.grid(True, which="major", color=GRID, linewidth=0.45, alpha=0.55)
    ax.grid(False, which="minor")
    ax.set_axisbelow(True)
    ax.set_box_aspect(1.0)
    ax.legend(
        handles=[snf_points, ne_points, fit_line, fixed_line],
        loc="upper right",
        frameon=False,
        ncol=1,
        handlelength=1.8,
        labelspacing=0.35,
    )

    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.20, top=0.96, wspace=0.30)
    fig.savefig(ROOT / "fig_main_critical_scaling.pdf")
    plt.close(fig)


def make_susceptibility_appendix_figure(rows):
    L = np.array([row["L"] for row in rows], dtype=float)
    chi_snf = np.array([row["chi_snf"] for row in rows], dtype=float)
    chi_snf_err = np.array([row["chi_snf_err"] for row in rows], dtype=float)
    chi_ne = np.array([row["chi_ne"] for row in rows], dtype=float)
    chi_ne_err = np.array([row["chi_ne_err"] for row in rows], dtype=float)
    L_curve = np.geomspace(L.min(), L.max(), 240)
    bkt_reference = chi_snf[0] * (L_curve / L[0]) ** (7.0 / 4.0)

    fig, ax = plt.subplots(figsize=(4.75, 3.00))
    ax.errorbar(
        L,
        chi_snf,
        yerr=chi_snf_err,
        fmt="-o",
        color=SNF_BLUE,
        markerfacecolor=SNF_BLUE,
        markeredgecolor="white",
        markeredgewidth=0.65,
        capsize=2.0,
        elinewidth=0.9,
        label="SNF",
        zorder=3,
    )
    ax.errorbar(
        L,
        chi_ne,
        yerr=chi_ne_err,
        fmt="--s",
        color=NE_GRAY,
        markerfacecolor="white",
        markeredgecolor=NE_GRAY,
        markeredgewidth=0.85,
        capsize=2.0,
        elinewidth=0.8,
        alpha=0.75,
        label="NE-MCMC",
        zorder=2,
    )
    ax.plot(
        L_curve,
        bkt_reference,
        ":",
        color=REFERENCE,
        linewidth=1.0,
        label=r"$L^{7/4}$ reference",
        zorder=1,
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(L, labels=[str(int(value)) for value in L])
    ax.set_xlim(14.5, 142)
    ax.set_xlabel(r"$L$")
    ax.set_ylabel(r"$\chi$")
    ax.grid(True, which="major", color=GRID, linewidth=0.45, alpha=0.55)
    ax.grid(False, which="minor")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False)
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.18, top=0.97)
    fig.savefig(ROOT / "fig_app_susceptibility_beta112.pdf")
    fig.savefig(ROOT / "fig_app_susceptibility_beta112.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    configure_style()
    performance_rows = parse_performance_table(ROOT / "table_perf.tex")
    eta_rows = parse_eta_table(ROOT / "table_eta.tex")
    make_method_figure()
    make_performance_figure(performance_rows)
    make_critical_scaling_figure(eta_rows)
    make_susceptibility_appendix_figure(eta_rows)
