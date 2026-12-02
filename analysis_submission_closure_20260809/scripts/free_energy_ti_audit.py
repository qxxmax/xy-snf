import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.integrate import simpson
from scipy.special import logsumexp


ROOT = Path(r"D:\thermohmcsnf2d\xy_snf")
OUT = ROOT / "analysis_submission_closure_20260809"
sys.path.insert(0, str(ROOT))

from snf_xy.mc_local import local_sweep, local_thermalize
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.physics import energy_density


def run_direction(beta_grid, chains, L, device, n_therm, settle, measure, skip, n_or):
    dtype = torch.float32
    x = local_thermalize(chains, L, float(beta_grid[0]), 1.0, device, dtype, n_therm=n_therm, n_or=n_or)
    masks = checkerboard_masks(L, L, device, dtype)
    curves = []
    for beta in beta_grid:
        beta = float(beta)
        delta = min(math.pi, 2.0 / max(beta, 0.2))
        for _ in range(settle):
            x = local_sweep(x, beta, 1.0, delta, masks, n_or=n_or)
        vals = []
        for _ in range(measure):
            for _ in range(skip):
                x = local_sweep(x, beta, 1.0, delta, masks, n_or=n_or)
            vals.append(energy_density(x).cpu().numpy())
        curves.append(np.mean(vals, axis=0))
        print(json.dumps({"beta": beta, "energy": float(np.mean(curves[-1]))}), flush=True)
    return np.asarray(curves)


def jarzynski(W):
    return float(-(logsumexp(-W) - math.log(len(W))))


def jarzynski_bootstrap(W, reps=4000):
    block = 512
    W = W[: len(W) // block * block].reshape(-1, block)
    shift = float(W.min())
    sums = np.exp(-W - (-shift)).sum(axis=1)
    rng = np.random.default_rng(20260809)
    out = np.empty(reps)
    for i in range(reps):
        total = sums[rng.integers(0, len(sums), len(sums))].sum()
        out[i] = -(math.log(total / W.size) - shift)
    q = np.quantile(out, (0.16, 0.5, 0.84))
    return {"q16": float(q[0]), "median": float(q[1]), "q84": float(q[2]), "sd": float(out.std(ddof=1))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--L", type=int, default=16)
    p.add_argument("--beta0", type=float, default=1.02)
    p.add_argument("--beta1", type=float, default=1.12)
    p.add_argument("--grid", type=int, default=51)
    p.add_argument("--chains", type=int, default=64)
    p.add_argument("--n-therm", type=int, default=1600)
    p.add_argument("--settle", type=int, default=12)
    p.add_argument("--measure", type=int, default=32)
    p.add_argument("--skip", type=int, default=2)
    p.add_argument("--n-or", type=int, default=4)
    p.add_argument("--memory-cap-gib", type=float, default=20.0)
    p.add_argument("--figure-only", action="store_true")
    a = p.parse_args()
    if a.figure_only:
        result = json.loads((OUT / "free_energy_ti_audit.json").read_text(encoding="utf-8"))
        make_figure(result)
        return
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.manual_seed(20260809)
    grid = np.linspace(a.beta0, a.beta1, a.grid)
    forward = run_direction(grid, a.chains, a.L, a.device, a.n_therm, a.settle, a.measure, a.skip, a.n_or)
    reverse_desc = run_direction(grid[::-1], a.chains, a.L, a.device, a.n_therm, a.settle, a.measure, a.skip, a.n_or)
    if a.device.startswith("cuda") and torch.cuda.max_memory_allocated() > a.memory_cap_gib * 1024 ** 3:
        raise MemoryError("self GPU allocation exceeded the configured memory cap")
    reverse = reverse_desc[::-1]
    v = a.L * a.L
    ti_f_chains = simpson(forward, x=grid, axis=0) * v
    ti_r_chains = simpson(reverse, x=grid, axis=0) * v
    ti_f = float(ti_f_chains.mean())
    ti_r = float(ti_r_chains.mean())
    se_f = float(ti_f_chains.std(ddof=1) / math.sqrt(a.chains))
    se_r = float(ti_r_chains.std(ddof=1) / math.sqrt(a.chains))
    ti = 0.5 * (ti_f + ti_r)
    stat = 0.5 * math.hypot(se_f, se_r)
    hysteresis = 0.5 * abs(ti_f - ti_r)
    total = math.hypot(stat, hysteresis)
    jarz = {}
    for method in ("ne", "snf"):
        path = ROOT / "configs_eta" / f"L{a.L}_{method}_b1.12.npz"
        with np.load(path, allow_pickle=False) as z:
            W = np.asarray(z["W"], dtype=np.float64)
        jarz[method] = {"source": str(path), "estimate": jarzynski(W), "bootstrap": jarzynski_bootstrap(W)}
    result = {
        "L": a.L,
        "beta0": a.beta0,
        "beta1": a.beta1,
        "protocol": vars(a),
        "peak_self_gpu_bytes": int(torch.cuda.max_memory_allocated()) if a.device.startswith("cuda") else 0,
        "thermodynamic_integration": {
            "forward": ti_f,
            "forward_se": se_f,
            "reverse": ti_r,
            "reverse_se": se_r,
            "combined": ti,
            "statistical_error": stat,
            "half_hysteresis": hysteresis,
            "total_error": total,
        },
        "jarzynski": jarz,
        "curve": [
            {"beta": float(b), "forward_energy": float(forward[i].mean()), "forward_se": float(forward[i].std(ddof=1) / math.sqrt(a.chains)), "reverse_energy": float(reverse[i].mean()), "reverse_se": float(reverse[i].std(ddof=1) / math.sqrt(a.chains))}
            for i, b in enumerate(grid)
        ],
    }
    (OUT / "free_energy_ti_audit.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    make_figure(result)
    print(json.dumps({"status": "complete", "ti": ti, "ti_total_error": total, "jarzynski": jarz}, indent=2))


def make_figure(result):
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
    axes[0].text(0.02, 0.96, "(a) TI reference", transform=axes[0].transAxes, va="top", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.2)
    names = ["NE", "SNF"]
    vals = np.array([result["jarzynski"]["ne"]["estimate"], result["jarzynski"]["snf"]["estimate"]]) - ti
    method_err = np.array([result["jarzynski"]["ne"]["bootstrap"]["sd"], result["jarzynski"]["snf"]["bootstrap"]["sd"]])
    errs = np.sqrt(tie * tie + method_err * method_err)
    axes[1].errorbar(range(2), vals, yerr=errs, fmt="o", capsize=3, color="#2A6F9E")
    axes[1].axhline(0, color="0.25", lw=0.8)
    axes[1].set_xticks(range(2), names)
    axes[1].set_ylabel("$\\Delta F-\\Delta F_{\\rm TI}$")
    axes[1].text(0.02, 0.96, "(b) free-energy closure", transform=axes[1].transAxes, va="top", fontsize=9)
    axes[1].grid(alpha=0.2)
    for i, (value, error) in enumerate(zip(vals, errs)):
        axes[1].annotate(f"$|z|={abs(value / error):.2f}$", (i, value), xytext=(7 if i == 0 else -58, -2), textcoords="offset points", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / "figures" / f"fig_free_energy_audit_combined_v2.{ext}", dpi=220 if ext == "png" else None)
    plt.close(fig)


if __name__ == "__main__":
    main()
