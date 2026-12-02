#!/usr/bin/env python3
"""Final unified figure entry point after rendered-preview review."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import make_main_figures_unified as base


def panel_label(ax, label):
    ax.text(
        -0.10,
        1.015,
        rf"\textbf{{({label})}}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.0,
        clip_on=False,
    )


def make_method_figure():
    fig, ax = plt.subplots(figsize=(7.15, 2.35))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.55,
        0.94,
        r"same $\beta$ schedule \qquad same $K_l$ \qquad same stochastic-sweep budget",
        ha="center",
        va="center",
        fontsize=8.2,
        color=base.REFERENCE,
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
        color=base.NE_GRAY,
        fontsize=9.0,
    )
    ax.text(
        0.02,
        y_snf_mid,
        r"\textbf{$O(2)$-SNF}",
        ha="left",
        va="center",
        color=base.SNF_BLUE,
        fontsize=9.0,
    )

    for y in (y_ne, y_snf):
        base.rounded_box(ax, (0.16, y), 0.085, h, r"$p_{\beta_0}$")
        base.rounded_box(ax, (0.785, y), 0.065, h, r"$x_{n_{\rm step}}$")

    base.rounded_box(
        ax, (0.35, y_ne), 0.075, h, r"$K_1$", facecolor=base.COMMON_FILL
    )
    ax.text(0.505, y_ne_mid, r"$\cdots$", ha="center", va="center", fontsize=11)
    base.rounded_box(
        ax, (0.62, y_ne), 0.075, h, r"$K_{n_{\rm step}}$", facecolor=base.COMMON_FILL
    )
    base.arrow(ax, 0.245, y_ne_mid, 0.35, y_ne_mid)
    base.arrow(ax, 0.425, y_ne_mid, 0.48, y_ne_mid)
    base.arrow(ax, 0.53, y_ne_mid, 0.62, y_ne_mid)
    base.arrow(ax, 0.695, y_ne_mid, 0.785, y_ne_mid)

    base.rounded_box(
        ax,
        (0.285, y_snf),
        0.055,
        h,
        r"$g_1$",
        facecolor=base.SNF_FILL,
        edgecolor=base.SNF_BLUE,
        linewidth=1.1,
    )
    base.rounded_box(
        ax, (0.385, y_snf), 0.06, h, r"$K_1$", facecolor=base.COMMON_FILL
    )
    ax.text(0.505, y_snf_mid, r"$\cdots$", ha="center", va="center", fontsize=11)
    base.rounded_box(
        ax,
        (0.565, y_snf),
        0.055,
        h,
        r"$g_{n_{\rm step}}$",
        facecolor=base.SNF_FILL,
        edgecolor=base.SNF_BLUE,
        linewidth=1.1,
    )
    base.rounded_box(
        ax, (0.665, y_snf), 0.06, h, r"$K_{n_{\rm step}}$", facecolor=base.COMMON_FILL
    )
    base.arrow(ax, 0.245, y_snf_mid, 0.285, y_snf_mid)
    base.arrow(ax, 0.34, y_snf_mid, 0.385, y_snf_mid)
    base.arrow(ax, 0.445, y_snf_mid, 0.475, y_snf_mid)
    base.arrow(ax, 0.535, y_snf_mid, 0.565, y_snf_mid)
    base.arrow(ax, 0.62, y_snf_mid, 0.665, y_snf_mid)
    base.arrow(ax, 0.725, y_snf_mid, 0.785, y_snf_mid)

    ax.text(
        0.925,
        y_ne_mid,
        r"$w=e^{-W}$",
        ha="center",
        va="center",
        fontsize=8.5,
        color=base.NE_GRAY,
    )
    ax.text(
        0.925,
        y_snf_mid,
        r"$w=e^{-W_{\rm SNF}}$",
        ha="center",
        va="center",
        fontsize=8.5,
        color=base.SNF_BLUE,
    )
    ax.text(
        0.51,
        0.315,
        r"$g_l$: learned, invertible, $O(2)$-equivariant; analytic $\log J_l$",
        ha="center",
        va="center",
        fontsize=8.1,
        color=base.REFERENCE,
    )

    y_chain = 0.105
    chain_x = (0.19, 0.50, 0.81)
    chain_text = (
        r"smaller work fluctuations",
        r"higher ESS",
        r"more stable critical scaling",
    )
    for x, label in zip(chain_x, chain_text):
        ax.text(
            x,
            y_chain,
            label,
            ha="center",
            va="center",
            color=base.SNF_BLUE,
            fontsize=8.5,
            fontweight="bold",
        )
    base.arrow(
        ax, 0.315, y_chain, 0.405, y_chain, color=base.SNF_BLUE, linewidth=1.0
    )
    base.arrow(
        ax, 0.585, y_chain, 0.635, y_chain, color=base.SNF_BLUE, linewidth=1.0
    )

    fig.savefig(base.ROOT / "fig_method.pdf")
    fig.savefig(base.ROOT / "fig_method.png", dpi=160)
    plt.close(fig)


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
            facecolor=base.SNF_BLUE,
            edgecolor="white",
            linewidth=0.55,
            alpha=0.92,
            zorder=3,
        )
    lo = min(min(row["var_ne"], row["var_snf"]) for row in rows) * 0.72
    hi = max(max(row["var_ne"], row["var_snf"]) for row in rows) * 1.30
    ax.plot(
        [lo, hi], [lo, hi], "--", color=base.REFERENCE, linewidth=0.9, zorder=1
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"$\operatorname{var}(W)_{\mathrm{NE\!-\!MCMC}}$")
    ax.set_ylabel(r"$\operatorname{var}(W)_{\rm SNF}$")
    panel_label(ax, "a")
    ax.text(
        0.05,
        0.91,
        r"25/25 cells below equality",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.3,
    )
    base.style_log_panel(ax)

    ax = axes[1]
    for lattice_size, marker in markers.items():
        subset = [row for row in rows if row["L"] == lattice_size]
        ax.scatter(
            [row["ess_ne"] for row in subset],
            [row["ess_snf"] for row in subset],
            marker=marker,
            s=31,
            facecolor=base.SNF_BLUE,
            edgecolor="white",
            linewidth=0.55,
            alpha=0.92,
            zorder=3,
        )
    lo = min(min(row["ess_ne"], row["ess_snf"]) for row in rows) * 0.52
    hi = max(max(row["ess_ne"], row["ess_snf"]) for row in rows) * 1.24
    ax.plot(
        [lo, hi], [lo, hi], "--", color=base.REFERENCE, linewidth=0.9, zorder=1
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"$\mathrm{ESS}_{\rm frac}^{\mathrm{NE\!-\!MCMC}}$")
    ax.set_ylabel(r"$\mathrm{ESS}_{\rm frac}^{\rm SNF}$")
    panel_label(ax, "b")
    ax.text(
        0.05,
        0.08,
        r"25/25 cells on or above equality",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.3,
    )
    base.style_log_panel(ax)

    handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            linestyle="",
            markerfacecolor=base.SNF_BLUE,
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
    fig.savefig(base.ROOT / "fig_performance.pdf")
    fig.savefig(base.ROOT / "fig_performance.png", dpi=160)
    plt.close(fig)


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
    log_a_fit, c_fit = base.fit_log_corrected_amplitude(
        L, mag_snf, mag_snf_err, reported_eta
    )
    log_a_fixed, c_fixed = base.fit_log_corrected_amplitude(
        L, mag_snf, mag_snf_err, fixed_eta
    )
    L_curve = np.geomspace(L.min(), L.max(), 240)

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.92))

    ax = axes[0]
    ax.plot(
        L,
        ess_snf,
        "-o",
        color=base.SNF_BLUE,
        markerfacecolor=base.SNF_BLUE,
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
        color=base.NE_GRAY,
        markerfacecolor="white",
        markeredgecolor=base.NE_GRAY,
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
            edgecolor=base.NE_GRAY,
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
            color=base.NE_GRAY,
        )

    annotation_offsets = [(5, -15), (0, 8), (5, 8), (-7, 8)]
    annotation_align = ["left", "center", "left", "right"]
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
            color=base.SNF_BLUE,
        )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(L, labels=[str(int(value)) for value in L])
    ax.set_xlim(14.5, 142)
    ax.set_ylim(2.8e-4, 1.35)
    ax.set_xlabel(r"$L$")
    ax.set_ylabel(r"$\mathrm{ESS}_{\rm frac}$")
    panel_label(ax, "a")
    ax.text(
        0.05,
        0.06,
        r"same $N=10^5$ trajectory budget",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.1,
        color=base.REFERENCE,
    )
    ax.legend(loc="upper right", frameon=False, handlelength=1.7)
    base.style_log_panel(ax)

    ax = axes[1]
    snf_points = ax.errorbar(
        L,
        mag_snf,
        yerr=mag_snf_err,
        fmt="o",
        color=base.SNF_BLUE,
        markerfacecolor=base.SNF_BLUE,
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
        color=base.NE_GRAY,
        markerfacecolor="white",
        markeredgecolor=base.NE_GRAY,
        markeredgewidth=0.85,
        capsize=2.0,
        elinewidth=0.8,
        alpha=0.65,
        label="NE-MCMC",
        zorder=3,
    )
    fit_line = ax.plot(
        L_curve,
        base.magnetization_curve(L_curve, log_a_fit, c_fit, reported_eta),
        "-",
        color=base.SNF_BLUE,
        linewidth=1.3,
        label=r"log-corrected fit",
        zorder=2,
    )[0]
    fixed_line = ax.plot(
        L_curve,
        base.magnetization_curve(L_curve, log_a_fixed, c_fixed, fixed_eta),
        "--",
        color=base.REFERENCE,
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
    panel_label(ax, "b")
    ax.text(
        0.05,
        0.08,
        r"$\eta=0.236(10)$",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.5,
        color=base.SNF_BLUE,
    )
    ax.grid(True, which="major", color=base.GRID, linewidth=0.45, alpha=0.55)
    ax.grid(False, which="minor")
    ax.set_axisbelow(True)
    ax.set_box_aspect(1.0)
    ax.legend(
        handles=[snf_points, ne_points, fit_line, fixed_line],
        loc="upper right",
        frameon=False,
        handlelength=1.8,
        labelspacing=0.35,
    )

    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.20, top=0.92, wspace=0.30)
    fig.savefig(base.ROOT / "fig_main_critical_scaling.pdf")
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
    snf_handle = ax.errorbar(
        L,
        chi_snf,
        yerr=chi_snf_err,
        fmt="-o",
        color=base.SNF_BLUE,
        markerfacecolor=base.SNF_BLUE,
        markeredgecolor="white",
        markeredgewidth=0.65,
        capsize=2.0,
        elinewidth=0.9,
        label="SNF",
        zorder=3,
    )
    ne_handle = ax.errorbar(
        L,
        chi_ne,
        yerr=chi_ne_err,
        fmt="--s",
        color=base.NE_GRAY,
        markerfacecolor="white",
        markeredgecolor=base.NE_GRAY,
        markeredgewidth=0.85,
        capsize=2.0,
        elinewidth=0.8,
        alpha=0.75,
        label="NE-MCMC",
        zorder=2,
    )
    reference_handle = ax.plot(
        L_curve,
        bkt_reference,
        ":",
        color=base.REFERENCE,
        linewidth=1.0,
        label=r"$L^{7/4}$ reference",
        zorder=1,
    )[0]
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(L, labels=[str(int(value)) for value in L])
    ax.set_xlim(14.5, 142)
    ax.set_xlabel(r"$L$")
    ax.set_ylabel(r"$\chi$")
    ax.grid(True, which="major", color=base.GRID, linewidth=0.45, alpha=0.55)
    ax.grid(False, which="minor")
    ax.set_axisbelow(True)
    ax.legend(
        handles=[snf_handle, ne_handle, reference_handle],
        loc="upper left",
        frameon=False,
    )
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.18, top=0.97)
    fig.savefig(base.ROOT / "fig_app_chi.pdf")
    fig.savefig(base.ROOT / "fig_app_chi.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    base.configure_style()
    plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"
    performance_rows = base.parse_performance_table(base.ROOT / "table_perf.tex")
    eta_rows = base.parse_eta_table(base.ROOT / "table_eta.tex")
    make_method_figure()
    make_performance_figure(performance_rows)
    make_critical_scaling_figure(eta_rows)
    make_susceptibility_appendix_figure(eta_rows)
