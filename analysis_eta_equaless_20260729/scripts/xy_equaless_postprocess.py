#!/usr/bin/env python3
"""Post-process the saved XY O(2)-SNF equal-ESS production run.

This script never edits or deletes raw samples.  It produces:

* a terminal equal-ESS analysis using every terminal L=128 sample;
* an all-sample analysis;
* a sequential pre-tail sensitivity analysis using the first 27 L=128 chunks;
* pass- and chunk-aware jackknife errors;
* block-bootstrap finite-size fits for
    <|m|> = A L^{-eta/2} (ln L)^c;
* publication-style ESS, observable, fit, and L=128 stability figures;
* an optional systematic-resampling helicity-modulus diagnostic;
* provenance, selections, CSV, JSON, and README artifacts.

The final L=128 chunk is retained in the primary analysis even when it lowers
the realized ESS.  The 27-chunk result is labelled only as a sequential
stability diagnostic.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIELDS = ("sw", "swM", "swM2", "swE", "swE2", "swV")
OBSERVABLES = ("mag", "energy", "chi", "cv", "vortex")


@dataclass
class Source:
    L: int
    files: list[Path]
    offsets: list[int]
    W: np.ndarray
    M: np.ndarray
    E: np.ndarray
    vortex: np.ndarray
    chunk_id: np.ndarray
    beta: float = 1.12

    @property
    def N(self) -> int:
        return int(self.W.size)


def stable_weight_stats(W: np.ndarray) -> dict[str, float]:
    logw = -np.asarray(W, dtype=np.float64)
    a = np.exp(logw - np.max(logw))
    s = float(np.sum(a))
    p = a / s
    ess = s * s / float(np.dot(a, a))
    k = max(1, int(math.ceil(0.01 * p.size)))
    return {
        "N": int(p.size),
        "ESS_abs": float(ess),
        "ESS_frac": float(ess / p.size),
        "max_weight": float(np.max(p)),
        "top10_mass": float(np.partition(p, -min(10, p.size))[-min(10, p.size) :].sum()),
        "top1pct_mass": float(np.partition(p, -k)[-k:].sum()),
    }


def load_source(L: int, files: Iterable[Path]) -> Source:
    paths = list(files)
    if not paths:
        raise FileNotFoundError(f"No files for L={L}")
    arrays: dict[str, list[np.ndarray]] = {k: [] for k in ("W", "M", "E", "vortex")}
    chunk_ids: list[np.ndarray] = []
    offsets = [0]
    beta = 1.12
    for chunk_index, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as data:
            n = int(data["W"].size)
            for key in arrays:
                arrays[key].append(np.asarray(data[key], dtype=np.float64))
            if "beta" in data:
                beta = float(np.ravel(data["beta"])[0])
        chunk_ids.append(np.full(n, chunk_index, dtype=np.int16))
        offsets.append(offsets[-1] + n)
    return Source(
        L=L,
        files=paths,
        offsets=offsets,
        W=np.concatenate(arrays["W"]),
        M=np.concatenate(arrays["M"]),
        E=np.concatenate(arrays["E"]),
        vortex=np.concatenate(arrays["vortex"]),
        chunk_id=np.concatenate(chunk_ids),
        beta=beta,
    )


def systematic_indices(total: int, n_select: int) -> np.ndarray:
    n_select = int(max(1, min(total, n_select)))
    return np.floor((np.arange(n_select, dtype=np.float64) + 0.5) * total / n_select).astype(
        np.int64
    )


def selection_ess(W: np.ndarray, idx: np.ndarray) -> float:
    return stable_weight_stats(W[idx])["ESS_abs"]


def choose_systematic_selection(W: np.ndarray, target: float) -> tuple[np.ndarray, dict]:
    total = int(W.size)
    full = stable_weight_stats(W)
    if full["ESS_abs"] <= target:
        idx = np.arange(total, dtype=np.int64)
        return idx, {
            "method": "all",
            "target_ESS": float(target),
            "realized_ESS": float(full["ESS_abs"]),
            "N_selected": total,
        }

    predicted = int(round(target / max(full["ESS_frac"], 1e-15)))
    lo = max(2, int(predicted * 0.55))
    hi = min(total, max(lo + 1, int(predicted * 1.55)))
    candidates = np.unique(np.linspace(lo, hi, 241).round().astype(int))
    best_n = predicted
    best_gap = float("inf")
    best_ess = float("nan")
    for n in candidates:
        idx = systematic_indices(total, int(n))
        ess = selection_ess(W, idx)
        gap = abs(ess - target)
        if gap < best_gap:
            best_gap, best_n, best_ess = gap, int(n), ess

    local_lo = max(2, best_n - 300)
    local_hi = min(total, best_n + 300)
    for n in range(local_lo, local_hi + 1):
        idx = systematic_indices(total, n)
        ess = selection_ess(W, idx)
        gap = abs(ess - target)
        if gap < best_gap:
            best_gap, best_n, best_ess = gap, n, ess
    idx = systematic_indices(total, best_n)
    return idx, {
        "method": "deterministic_systematic_over_generation_order",
        "target_ESS": float(target),
        "realized_ESS": float(best_ess),
        "ESS_gap": float(best_ess - target),
        "N_selected": int(best_n),
        "N_available": total,
        "index_formula": "floor((j+0.5)*N_available/N_selected)",
    }


def make_sufficient(
    source: Source, idx: np.ndarray, group_kind: str
) -> tuple[np.ndarray, np.ndarray]:
    idx = np.asarray(idx, dtype=np.int64)
    W = source.W[idx]
    logw = -W
    a = np.exp(logw - np.max(logw))
    if group_kind == "pass512":
        group = idx // 512
    elif group_kind == "chunk":
        group = source.chunk_id[idx].astype(np.int64)
    else:
        raise ValueError(group_kind)
    labels, inv = np.unique(group, return_inverse=True)
    cols = [
        np.bincount(inv, weights=a),
        np.bincount(inv, weights=a * source.M[idx]),
        np.bincount(inv, weights=a * source.M[idx] ** 2),
        np.bincount(inv, weights=a * source.E[idx]),
        np.bincount(inv, weights=a * source.E[idx] ** 2),
        np.bincount(inv, weights=a * source.vortex[idx]),
    ]
    return labels, np.column_stack(cols)


def observables_from_sum(s: np.ndarray, beta: float, V: int) -> dict[str, np.ndarray]:
    sw, swM, swM2, swE, swE2, swV = np.moveaxis(np.asarray(s), -1, 0)
    mag = swM / sw
    energy_total = swE / sw
    return {
        "mag": mag,
        "energy": energy_total / V,
        "chi": beta * V * (swM2 / sw - mag**2),
        "cv": beta**2 / V * (swE2 / sw - energy_total**2),
        "vortex": swV / sw,
    }


def jackknife_from_blocks(blocks: np.ndarray, beta: float, V: int) -> dict[str, float]:
    b = int(blocks.shape[0])
    if b < 2:
        return {key: float("nan") for key in OBSERVABLES}
    total = blocks.sum(axis=0)
    deleted = total[None, :] - blocks
    vals = observables_from_sum(deleted, beta, V)
    out = {}
    for key, value in vals.items():
        mean = float(np.mean(value))
        out[key] = float(np.sqrt((b - 1) / b * np.sum((value - mean) ** 2)))
    return out


def analyze_selection(source: Source, idx: np.ndarray) -> tuple[dict, dict]:
    idx = np.asarray(idx, dtype=np.int64)
    V = source.L * source.L
    stats = stable_weight_stats(source.W[idx])
    _, pass_blocks = make_sufficient(source, idx, "pass512")
    _, chunk_blocks = make_sufficient(source, idx, "chunk")
    central = observables_from_sum(pass_blocks.sum(axis=0), source.beta, V)
    err_pass = jackknife_from_blocks(pass_blocks, source.beta, V)
    err_chunk = jackknife_from_blocks(chunk_blocks, source.beta, V)
    result: dict[str, object] = {
        **stats,
        "L": source.L,
        "beta": source.beta,
        "N_pass_blocks": int(pass_blocks.shape[0]),
        "N_chunk_blocks": int(chunk_blocks.shape[0]),
    }
    for key in OBSERVABLES:
        value = float(np.asarray(central[key]))
        ep = float(err_pass[key])
        ec = float(err_chunk[key])
        components = [x for x in (ep, ec if source.L == 128 else float("nan")) if np.isfinite(x)]
        conservative = max(components) if components else float("nan")
        result[key] = value
        result[key + "_err"] = conservative
        result[key + "_err_pass512"] = ep
        result[key + "_err_chunk"] = ec
    aux = {"pass_blocks": pass_blocks, "chunk_blocks": chunk_blocks}
    return result, aux


def wls_fit(
    Ls: np.ndarray, mag: np.ndarray, mag_err: np.ndarray, fixed_eta: float | None = None
) -> dict:
    lnL = np.log(Ls)
    lnlnL = np.log(lnL)
    y = np.log(mag)
    sigma = np.maximum(mag_err / mag, 1e-12)
    if fixed_eta is None:
        X = np.column_stack([np.ones_like(lnL), lnL, lnlnL])
        names = ["logA", "slope_lnL", "c"]
        adjusted = y
    else:
        slope = -fixed_eta / 2
        X = np.column_stack([np.ones_like(lnL), lnlnL])
        names = ["logA", "c"]
        adjusted = y - slope * lnL
    W = np.diag(1.0 / sigma**2)
    cov = np.linalg.inv(X.T @ W @ X)
    coef = cov @ (X.T @ W @ adjusted)
    if fixed_eta is None:
        prediction = X @ coef
        eta = float(-2 * coef[1])
        eta_err_cov = float(2 * math.sqrt(max(cov[1, 1], 0.0)))
        c = float(coef[2])
        eta_c_corr = float(
            -cov[1, 2] / math.sqrt(max(cov[1, 1] * cov[2, 2], 1e-300))
        )
    else:
        prediction = X @ coef + (-fixed_eta / 2) * lnL
        eta = float(fixed_eta)
        eta_err_cov = 0.0
        c = float(coef[1])
        eta_c_corr = float("nan")
    residual = y - prediction
    chi2 = float(np.sum((residual / sigma) ** 2))
    dof = int(len(Ls) - len(coef))
    return {
        "parameter_names": names,
        "parameters": [float(x) for x in coef],
        "covariance": cov.tolist(),
        "eta": eta,
        "eta_err_cov": eta_err_cov,
        "c": c,
        "eta_c_correlation": eta_c_corr,
        "chi2": chi2,
        "dof": dof,
        "chi2_per_dof": float(chi2 / dof) if dof > 0 else None,
        "residual_log": [float(x) for x in residual],
        "standardized_residual": [float(x) for x in residual / sigma],
        "prediction_mag": [float(x) for x in np.exp(prediction)],
    }


def bootstrap_fit(
    Ls: list[int],
    records: dict[int, dict],
    aux: dict[int, dict],
    n_boot: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    central_err = np.array([records[L]["mag_err"] for L in Ls], dtype=float)
    samples = np.empty(n_boot, dtype=np.float64)
    c_samples = np.empty(n_boot, dtype=np.float64)
    fixed_c = np.empty(n_boot, dtype=np.float64)
    for r in range(n_boot):
        mags = []
        for L in Ls:
            blocks = aux[L]["chunk_blocks"] if L == 128 else aux[L]["pass_blocks"]
            b = blocks.shape[0]
            counts = rng.multinomial(b, np.full(b, 1.0 / b))
            total = counts @ blocks
            obs = observables_from_sum(total, records[L]["beta"], L * L)
            mags.append(float(obs["mag"]))
        mags_a = np.asarray(mags)
        free = wls_fit(np.asarray(Ls, float), mags_a, central_err, None)
        fixed = wls_fit(np.asarray(Ls, float), mags_a, central_err, 0.25)
        samples[r] = free["eta"]
        c_samples[r] = free["c"]
        fixed_c[r] = fixed["c"]
    q = np.quantile(samples, [0.025, 0.16, 0.5, 0.84, 0.975])
    return {
        "n_boot": int(n_boot),
        "seed": int(seed),
        "eta_mean": float(np.mean(samples)),
        "eta_std": float(np.std(samples, ddof=1)),
        "eta_quantiles": {
            "q2.5": float(q[0]),
            "q16": float(q[1]),
            "q50": float(q[2]),
            "q84": float(q[3]),
            "q97.5": float(q[4]),
        },
        "c_mean": float(np.mean(c_samples)),
        "c_std": float(np.std(c_samples, ddof=1)),
        "fixed_eta_1_4_c_mean": float(np.mean(fixed_c)),
        "fixed_eta_1_4_c_std": float(np.std(fixed_c, ddof=1)),
        "_eta_samples": samples,
        "_c_samples": c_samples,
    }


def fit_view(
    name: str,
    records: dict[int, dict],
    aux: dict[int, dict],
    n_boot: int,
    seed: int,
) -> tuple[dict, dict[str, np.ndarray]]:
    Ls = sorted(records)
    L = np.asarray(Ls, dtype=float)
    mag = np.asarray([records[x]["mag"] for x in Ls], dtype=float)
    err = np.asarray([records[x]["mag_err"] for x in Ls], dtype=float)
    free = wls_fit(L, mag, err, None)
    fixed = wls_fit(L, mag, err, 0.25)
    boot = bootstrap_fit(Ls, records, aux, n_boot, seed)
    arrays = {
        name + "_eta_boot": boot.pop("_eta_samples"),
        name + "_c_boot": boot.pop("_c_samples"),
    }
    return {
        "view": name,
        "Ls": Ls,
        "model": "<|m|> = A L^{-eta/2} (ln L)^c",
        "free_eta": free,
        "fixed_eta_1_4": fixed,
        "block_bootstrap": boot,
    }, arrays


def save_csv(path: Path, all_records: dict[str, dict[int, dict]]) -> None:
    columns = [
        "view",
        "L",
        "N",
        "ESS_abs",
        "ESS_frac",
        "max_weight",
        "top10_mass",
        "top1pct_mass",
        "N_pass_blocks",
        "N_chunk_blocks",
    ]
    for key in OBSERVABLES:
        columns.extend(
            [key, key + "_err", key + "_err_pass512", key + "_err_chunk"]
        )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for view, records in all_records.items():
            for L, record in sorted(records.items()):
                writer.writerow({k: view if k == "view" else record.get(k) for k in columns})


def fit_curve(L: np.ndarray, fit: dict) -> np.ndarray:
    p = fit["parameters"]
    if len(p) == 3:
        return np.exp(p[0] + p[1] * np.log(L) + p[2] * np.log(np.log(L)))
    eta = fit["eta"]
    return np.exp(p[0] - eta / 2 * np.log(L) + p[1] * np.log(np.log(L)))


def make_plots(
    outdir: Path,
    root: Path,
    records: dict[str, dict[int, dict]],
    fits: dict[str, dict],
    sources: dict[int, Source],
) -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.3,
            "savefig.transparent": False,
        }
    )
    Ls = np.asarray(sorted(sources), dtype=float)
    main = records["equaless_terminal"]
    full = records["all_terminal"]
    ess_full = np.array([full[int(L)]["ESS_abs"] for L in Ls])
    target = min(x["ESS_abs"] for x in main.values())

    ne_ess = []
    for L in Ls.astype(int):
        p = root / "configs_eta" / f"L{L}_ne_b1.12.npz"
        if p.exists():
            with np.load(p, allow_pickle=False) as d:
                ne_ess.append(stable_weight_stats(d["W"])["ESS_abs"])
        else:
            ne_ess.append(float("nan"))
    ne_ess = np.asarray(ne_ess)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axes[0]
    ax.plot(Ls, ess_full, "o-", label="SNF, terminal data")
    if np.all(np.isfinite(ne_ess)):
        ax.plot(Ls, ne_ess, "s--", label="NE, historical $N=100352$")
    ax.axhline(target, color="0.35", ls=":", label=f"matched ESS={target:.0f}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(Ls)
    ax.set_xticklabels([str(int(x)) for x in Ls])
    ax.set_xlabel("$L$")
    ax.set_ylabel("absolute ESS")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False)
    ax.text(0.03, 0.95, "(a)", transform=ax.transAxes, va="top", fontweight="bold")

    ax = axes[1]
    mag = np.asarray([main[int(L)]["mag"] for L in Ls])
    err = np.asarray([main[int(L)]["mag_err"] for L in Ls])
    ax.errorbar(Ls, mag, yerr=err, fmt="o", mfc="white", capsize=2.5, label="equal-ESS SNF")
    dense = np.geomspace(Ls.min(), Ls.max(), 200)
    ax.plot(dense, fit_curve(dense, fits["equaless_terminal"]["free_eta"]), label="free $\\eta$, log-corrected")
    ax.plot(
        dense,
        fit_curve(dense, fits["equaless_terminal"]["fixed_eta_1_4"]),
        "--",
        label="fixed $\\eta=1/4$",
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(Ls)
    ax.set_xticklabels([str(int(x)) for x in Ls])
    ax.set_xlabel("$L$")
    ax.set_ylabel("$\\langle |m|\\rangle$")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False)
    ax.text(0.03, 0.95, "(b)", transform=ax.transAxes, va="top", fontweight="bold")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"fig_equaless_main.{ext}", dpi=220 if ext == "png" else None)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    specs = [
        ("mag", "$\\langle |m|\\rangle$"),
        ("energy", "$\\langle E\\rangle/V$"),
        ("chi", "$\\chi$"),
        ("vortex", "$\\rho_v$"),
    ]
    for ax, (key, ylabel), tag in zip(axes.ravel(), specs, ("(a)", "(b)", "(c)", "(d)")):
        y = np.array([main[int(L)][key] for L in Ls])
        e = np.array([main[int(L)][key + "_err"] for L in Ls])
        yf = np.array([full[int(L)][key] for L in Ls])
        ax.errorbar(Ls, y, yerr=e, fmt="o-", mfc="white", capsize=2.5, label="equal ESS")
        ax.plot(Ls, yf, "s--", alpha=0.75, label="all samples")
        ax.set_xscale("log", base=2)
        if key in {"chi"}:
            ax.set_yscale("log")
        ax.set_xticks(Ls)
        ax.set_xticklabels([str(int(x)) for x in Ls])
        ax.set_xlabel("$L$")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25, which="both")
        ax.text(0.03, 0.95, tag, transform=ax.transAxes, va="top", fontweight="bold")
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(
            outdir / f"fig_equaless_observables.{ext}",
            dpi=220 if ext == "png" else None,
        )
    plt.close(fig)

    src = sources[128]
    chunk_end = np.asarray(src.offsets[1:], dtype=int)
    ess = []
    mag = []
    maxw = []
    for n in chunk_end:
        st = stable_weight_stats(src.W[:n])
        ess.append(st["ESS_abs"])
        maxw.append(st["max_weight"])
        idx = np.arange(n)
        logw = -src.W[idx]
        a = np.exp(logw - logw.max())
        mag.append(float(np.dot(a, src.M[idx]) / a.sum()))
    x = np.arange(1, len(chunk_end) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.8))
    axes[0].plot(x, ess, "o-", ms=3)
    axes[0].set_ylabel("cumulative ESS")
    axes[1].plot(x, maxw, "o-", ms=3)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("maximum normalized weight")
    axes[2].plot(x, mag, "o-", ms=3)
    axes[2].set_ylabel("$\\langle|m|\\rangle$")
    for i, ax in enumerate(axes):
        ax.set_xlabel("completed L=128 chunk")
        ax.grid(alpha=0.25)
        ax.text(0.03, 0.95, f"({chr(97+i)})", transform=ax.transAxes, va="top", fontweight="bold")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(
            outdir / f"fig_L128_weight_stability.{ext}",
            dpi=220 if ext == "png" else None,
        )
    plt.close(fig)


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            data = handle.read(chunk)
            if not data:
                break
            digest.update(data)
    return digest.hexdigest()


def summary_mode(args: argparse.Namespace) -> None:
    root = args.xy_root
    sample_dir = args.sample_dir
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "selections").mkdir(exist_ok=True)

    sources = {
        16: load_source(16, [root / "configs_eta" / "L16_snf_b1.12.npz"]),
        32: load_source(32, sorted(sample_dir.glob("L32_snf_b1.12_*.npz"))),
        64: load_source(64, sorted(sample_dir.glob("L64_snf_b1.12_*.npz"))),
        128: load_source(128, sorted(sample_dir.glob("L128_snf_b1.12_*.npz"))),
    }
    if len(sources[128].files) != 28:
        raise RuntimeError(f"Expected 28 completed L=128 chunks, found {len(sources[128].files)}")

    full_stats = {L: stable_weight_stats(src.W) for L, src in sources.items()}
    terminal_target = min(x["ESS_abs"] for x in full_stats.values())
    pre_cut = sources[128].offsets[-2]
    pre_stats = {
        L: stable_weight_stats(src.W if L != 128 else src.W[:pre_cut])
        for L, src in sources.items()
    }
    pre_target = min(x["ESS_abs"] for x in pre_stats.values())

    view_specs: dict[str, dict[int, np.ndarray]] = {
        "all_terminal": {
            L: np.arange(src.N, dtype=np.int64) for L, src in sources.items()
        },
        "equaless_terminal": {},
        "equaless_pre_tail": {},
    }
    selection_meta: dict[str, dict[str, dict]] = {
        "all_terminal": {},
        "equaless_terminal": {},
        "equaless_pre_tail": {},
    }
    for L, src in sources.items():
        selection_meta["all_terminal"][str(L)] = {
            "method": "all",
            "N_selected": src.N,
            "realized_ESS": full_stats[L]["ESS_abs"],
        }
        if L == 128:
            idx = np.arange(src.N, dtype=np.int64)
            meta = {
                "method": "all_terminal_L128",
                "N_selected": src.N,
                "target_ESS": terminal_target,
                "realized_ESS": full_stats[L]["ESS_abs"],
            }
        else:
            idx, meta = choose_systematic_selection(src.W, terminal_target)
        view_specs["equaless_terminal"][L] = idx
        selection_meta["equaless_terminal"][str(L)] = meta

        available = src.N if L != 128 else pre_cut
        if L == 128:
            idx_pre = np.arange(available, dtype=np.int64)
            meta_pre = {
                "method": "all_first_27_chunks_sequential_sensitivity",
                "N_selected": available,
                "target_ESS": pre_target,
                "realized_ESS": pre_stats[L]["ESS_abs"],
            }
        else:
            idx_local, meta_pre = choose_systematic_selection(src.W[:available], pre_target)
            idx_pre = idx_local
        view_specs["equaless_pre_tail"][L] = idx_pre
        selection_meta["equaless_pre_tail"][str(L)] = meta_pre

    for view, by_L in view_specs.items():
        for L, idx in by_L.items():
            if view != "all_terminal" or L != 128:
                np.save(outdir / "selections" / f"{view}_L{L}_indices.npy", idx)

    all_records: dict[str, dict[int, dict]] = {}
    all_aux: dict[str, dict[int, dict]] = {}
    for view, by_L in view_specs.items():
        all_records[view] = {}
        all_aux[view] = {}
        for L, idx in by_L.items():
            record, aux = analyze_selection(sources[L], idx)
            all_records[view][L] = record
            all_aux[view][L] = aux

    fits: dict[str, dict] = {}
    boot_arrays: dict[str, np.ndarray] = {}
    for i, view in enumerate(("equaless_terminal", "all_terminal", "equaless_pre_tail")):
        fit, arrays = fit_view(
            view,
            all_records[view],
            all_aux[view],
            args.n_boot,
            args.seed + i * 1000,
        )
        fits[view] = fit
        boot_arrays.update(arrays)
    np.savez_compressed(outdir / "fit_bootstrap_samples.npz", **boot_arrays)

    json_records = {
        view: {str(L): rec for L, rec in by_L.items()}
        for view, by_L in all_records.items()
    }
    result = {
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "primary_view": "equaless_terminal",
        "terminal_common_ESS": terminal_target,
        "pre_tail_common_ESS": pre_target,
        "views": json_records,
        "selection": selection_meta,
        "fits": fits,
        "interpretation_guardrails": {
            "terminal_L128_included": True,
            "pre_tail_is_only_sequential_sensitivity": True,
            "raw_N_is_not_used_as_effective_statistics": True,
            "L128_error_rule": "max(delete-one-pass512 jackknife, delete-one-chunk jackknife)",
            "other_L_error_rule": "delete-one-pass512 jackknife",
            "fit_bootstrap": "resample pass512 blocks for L<128 and whole chunks for L=128",
            "L16_protocol_note": "legacy L=16 input uses the previously available checkpoint/protocol; precise_eta.py documents a g=0.40 fallback",
        },
    }
    with (outdir / "equaless_results.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=True)
    save_csv(outdir / "observables_all_views.csv", all_records)
    make_plots(outdir, root, all_records, fits, sources)

    provenance = {
        "created_at": result["created_at"],
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "script": str(Path(__file__).resolve()),
        "arguments": vars(args),
        "inputs": [],
    }
    for L, source in sources.items():
        for path in source.files:
            provenance["inputs"].append(
                {
                    "L": L,
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "sha256": None,
                    "zip_crc_prevalidated": True,
                }
            )
    with (outdir / "provenance.json").open("w", encoding="utf-8") as handle:
        json.dump(provenance, handle, indent=2, ensure_ascii=False)

    primary_fit = fits["equaless_terminal"]
    q = primary_fit["block_bootstrap"]["eta_quantiles"]
    readme = f"""# XY O(2)-SNF equal-ESS analysis

Primary common absolute ESS: **{terminal_target:.6f}**.

The primary L=128 estimate includes all 28 immutable chunks.  The final chunk is
not removed even though its single-chunk ESS is unusually small and it lowers
the terminal cumulative ESS.  `equaless_pre_tail` is a labelled sequential
stability diagnostic, not the preferred result.

Primary log-corrected fit:

- central eta = {primary_fit['free_eta']['eta']:.8f}
- covariance-only eta error = {primary_fit['free_eta']['eta_err_cov']:.8f}
- block-bootstrap eta median [16%,84%] = {q['q50']:.8f} [{q['q16']:.8f},{q['q84']:.8f}]
- fixed eta=1/4 chi2/dof = {primary_fit['fixed_eta_1_4']['chi2_per_dof']}

Uncertainties use delete-one-pass (512 trajectories) jackknife.  For L=128 the
reported error is the larger of pass-jackknife and whole-chunk jackknife.
Finite-size fit bootstraps resample pass blocks for L<128 and whole chunks for
L=128.

`provenance.json` initially records paths, sizes, and prior ZIP-CRC validation.
Run this script with `--mode hash` to add SHA256 digests.  Run `--mode helicity`
for the systematic-resampling helicity diagnostic.
"""
    (outdir / "README.md").write_text(readme, encoding="utf-8")

    print(json.dumps({
        "status": "SUMMARY_COMPLETE",
        "outdir": str(outdir),
        "terminal_common_ESS": terminal_target,
        "eta": primary_fit["free_eta"]["eta"],
        "eta_cov_err": primary_fit["free_eta"]["eta_err_cov"],
        "eta_boot_q16": q["q16"],
        "eta_boot_q50": q["q50"],
        "eta_boot_q84": q["q84"],
        "fixed_eta_chi2_dof": primary_fit["fixed_eta_1_4"]["chi2_per_dof"],
    }, indent=2))


def systematic_resamples(
    normalized_weights: np.ndarray, n_draw: int, n_rep: int, seed: int
) -> list[np.ndarray]:
    cdf = np.cumsum(normalized_weights)
    cdf[-1] = 1.0
    rng = np.random.default_rng(seed)
    out = []
    base = np.arange(n_draw, dtype=np.float64) / n_draw
    for _ in range(n_rep):
        u0 = rng.uniform(0.0, 1.0 / n_draw)
        out.append(np.searchsorted(cdf, base + u0, side="right").astype(np.int64))
    return out


def theta_values_for_indices(source: Source, indices: np.ndarray, batch: int) -> tuple[np.ndarray, np.ndarray]:
    indices = np.asarray(indices, dtype=np.int64)
    order = np.argsort(indices)
    sorted_idx = indices[order]
    A_sorted = np.empty(sorted_idx.size, dtype=np.float64)
    B2_sorted = np.empty(sorted_idx.size, dtype=np.float64)
    for chunk_index, path in enumerate(source.files):
        start, stop = source.offsets[chunk_index], source.offsets[chunk_index + 1]
        lo = int(np.searchsorted(sorted_idx, start, side="left"))
        hi = int(np.searchsorted(sorted_idx, stop, side="left"))
        if hi <= lo:
            continue
        local = sorted_idx[lo:hi] - start
        with np.load(path, allow_pickle=False) as data:
            theta = np.asarray(data["theta_f16"])
        for s in range(0, local.size, batch):
            loc = local[s : s + batch]
            th = theta[loc].astype(np.float32)
            d = th - np.roll(th, -1, axis=1)
            A_sorted[lo + s : lo + s + loc.size] = np.cos(d).sum(axis=(1, 2))
            B = np.sin(d).sum(axis=(1, 2))
            B2_sorted[lo + s : lo + s + loc.size] = B * B
        del theta
        gc.collect()
        print(f"helicity theta read L={source.L} chunk={chunk_index+1}/{len(source.files)}", flush=True)
    A = np.empty_like(A_sorted)
    B2 = np.empty_like(B2_sorted)
    A[order] = A_sorted
    B2[order] = B2_sorted
    return A, B2


def helicity_mode(args: argparse.Namespace) -> None:
    outdir = args.outdir
    result_path = outdir / "equaless_results.json"
    if not result_path.exists():
        raise FileNotFoundError("Run --mode summary first")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    target = float(result["terminal_common_ESS"])
    n_draw = max(100, int(math.floor(target)))
    root, sample_dir = args.xy_root, args.sample_dir
    sources = {
        16: load_source(16, [root / "configs_eta" / "L16_snf_b1.12.npz"]),
        32: load_source(32, sorted(sample_dir.glob("L32_snf_b1.12_*.npz"))),
        64: load_source(64, sorted(sample_dir.glob("L64_snf_b1.12_*.npz"))),
        128: load_source(128, sorted(sample_dir.glob("L128_snf_b1.12_*.npz"))),
    }
    helicity = {}
    for L, source in sources.items():
        sel_path = outdir / "selections" / f"equaless_terminal_L{L}_indices.npy"
        idx = np.arange(source.N, dtype=np.int64) if L == 128 else np.load(sel_path)
        logw = -source.W[idx]
        a = np.exp(logw - logw.max())
        p = a / a.sum()
        reps_local = systematic_resamples(p, n_draw, args.helicity_reps, args.seed + L)
        union_local = np.unique(np.concatenate(reps_local))
        union_global = idx[union_local]
        A, B2 = theta_values_for_indices(source, union_global, args.theta_batch)
        lookup = {int(g): i for i, g in enumerate(union_global)}
        vals = []
        for rep in reps_local:
            global_rep = idx[rep]
            positions = np.fromiter((lookup[int(g)] for g in global_rep), dtype=np.int64)
            vals.append(float((np.mean(A[positions]) - source.beta * np.mean(B2[positions])) / (L * L)))
        vals_a = np.asarray(vals)
        helicity[str(L)] = {
            "method": "systematic_resampling_from_terminal_equalESS_SNIS_weights",
            "n_draw_per_rep": n_draw,
            "n_rep": args.helicity_reps,
            "n_unique_theta_evaluated": int(union_global.size),
            "value_mean": float(np.mean(vals_a)),
            "resampling_sd": float(np.std(vals_a, ddof=1)),
            "mean_mc_se": float(np.std(vals_a, ddof=1) / math.sqrt(args.helicity_reps)),
            "q16": float(np.quantile(vals_a, 0.16)),
            "q50": float(np.quantile(vals_a, 0.50)),
            "q84": float(np.quantile(vals_a, 0.84)),
            "universal_2T_over_pi": float(2.0 / source.beta / np.pi),
            "diagnostic_not_exact_SNIS": True,
        }
        print("helicity", L, helicity[str(L)], flush=True)
    result["helicity_resampling_diagnostic"] = helicity
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    Ls = np.array(sorted(int(x) for x in helicity))
    y = np.array([helicity[str(L)]["value_mean"] for L in Ls])
    e = np.array([helicity[str(L)]["resampling_sd"] for L in Ls])
    universal = 2.0 / 1.12 / np.pi
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.errorbar(Ls, y, yerr=e, fmt="o-", mfc="white", capsize=3)
    ax.axhline(universal, color="0.35", ls="--", label="$2T/\\pi$")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ls)
    ax.set_xticklabels([str(x) for x in Ls])
    ax.set_xlabel("$L$")
    ax.set_ylabel("$\\Upsilon$")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"fig_helicity_resampled.{ext}", dpi=220 if ext == "png" else None)
    plt.close(fig)
    with (outdir / "README.md").open("a", encoding="utf-8") as handle:
        handle.write(
            "\n## Helicity diagnostic\n\n"
            "The helicity figure uses repeated systematic resampling from the "
            "terminal equal-ESS SNIS weights. It is a computationally bounded "
            "diagnostic, explicitly not an exact all-configuration SNIS helicity "
            "sum. The JSON reports resampling spread and Monte Carlo error.\n"
        )
    print(json.dumps({"status": "HELICITY_COMPLETE", "outdir": str(outdir)}, indent=2))


def hash_mode(args: argparse.Namespace) -> None:
    path = args.outdir / "provenance.json"
    provenance = json.loads(path.read_text(encoding="utf-8"))
    for i, item in enumerate(provenance["inputs"]):
        p = Path(item["path"])
        item["sha256"] = sha256_file(p)
        print(f"sha256 {i+1}/{len(provenance['inputs'])} {p.name}", flush=True)
    provenance["hash_completed_at"] = datetime.now(timezone.utc).astimezone().isoformat()
    path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "HASH_COMPLETE", "outdir": str(args.outdir)}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("summary", "helicity", "hash"), required=True)
    parser.add_argument(
        "--xy-root", type=Path, default=Path(r"D:\thermohmcsnf2d\xy_snf")
    )
    parser.add_argument(
        "--sample-dir",
        type=Path,
        default=Path(r"D:\thermohmcsnf2d\xy_snf\configs_eta_equaless_20260728"),
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path(r"D:\thermohmcsnf2d\xy_snf\analysis_eta_equaless_20260729"),
    )
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument("--helicity-reps", type=int, default=64)
    parser.add_argument("--theta-batch", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.xy_root = args.xy_root.resolve()
    args.sample_dir = args.sample_dir.resolve()
    args.outdir = args.outdir.resolve()
    if args.mode == "summary":
        summary_mode(args)
    elif args.mode == "helicity":
        helicity_mode(args)
    elif args.mode == "hash":
        hash_mode(args)


if __name__ == "__main__":
    main()
