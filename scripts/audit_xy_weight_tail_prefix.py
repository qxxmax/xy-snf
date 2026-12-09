from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import psutil
from scipy.special import logsumexp


def gpdfit(excess: np.ndarray) -> float:
    y = np.sort(excess[excess > 0])
    n = len(y)
    if n < 10:
        return float("nan")
    m = 30 + int(math.sqrt(n))
    b = 1 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))
    b /= 3.0 * y[int(n / 4 + 0.5) - 1]
    b += 1.0 / y[-1]
    k = np.log1p(-b[:, None] * y).mean(axis=1)
    ll = n * (np.log(-(b / k)) - k - 1)
    w = np.exp(ll - logsumexp(ll))
    b_post = float(np.sum(b * w))
    k_post = float(np.log1p(-b_post * y).mean())
    return float((n * k_post + 5.0) / (n + 10.0))


def psis_khat(logw: np.ndarray) -> float:
    ratios = np.sort(np.exp(logw - np.max(logw)))
    n_tail = math.ceil(min(0.2 * len(ratios), 3.0 * math.sqrt(len(ratios))))
    n_tail = min(max(n_tail, 25), len(ratios) - 1)
    cutoff = ratios[-n_tail - 1]
    return gpdfit(ratios[-n_tail:] - cutoff)


def metrics(logw: np.ndarray) -> dict[str, float | int]:
    q = np.exp(logw - np.max(logw))
    q /= q.sum()
    qs = np.sort(q)[::-1]
    n = len(q)
    n01 = max(1, math.ceil(0.001 * n))
    n1 = max(1, math.ceil(0.01 * n))
    ess = 1.0 / np.sum(q * q)
    entropy_ess = np.exp(-np.sum(q * np.log(np.maximum(q, np.finfo(float).tiny))))
    return {
        "N": n,
        "ESS_abs": float(ess),
        "ESS_frac": float(ess / n),
        "entropy_ESS_abs": float(entropy_ess),
        "entropy_ESS_frac": float(entropy_ess / n),
        "khat": psis_khat(logw),
        "max_weight": float(qs[0]),
        "top_0p1pct_mass": float(qs[:n01].sum()),
        "top_1pct_mass": float(qs[:n1].sum()),
    }


def load_w(paths: list[Path]) -> np.ndarray:
    arrays = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            arrays.append(np.asarray(data["W"], dtype=np.float64))
    return np.concatenate(arrays)


def prefixes(n: int) -> list[int]:
    base = [512, 1024, 2048, 4096, 8192, 16384, 32768, 50176, 65536, 100096]
    return sorted(set([x for x in base if x <= n] + [n]))


def block_bootstrap(logw: np.ndarray, block_size: int, n_boot: int, seed: int) -> dict:
    n_blocks = len(logw) // block_size
    used = n_blocks * block_size
    blocks = logw[:used].reshape(n_blocks, block_size)
    rng = np.random.default_rng(seed)
    out = {"ESS_frac": [], "khat": [], "max_weight": []}
    for _ in range(n_boot):
        sample = blocks[rng.integers(0, n_blocks, n_blocks)].reshape(-1)
        rec = metrics(sample)
        for key in out:
            out[key].append(rec[key])
    result = {
        "block_size": block_size,
        "n_blocks": n_blocks,
        "N_used": used,
        "n_boot": n_boot,
        "seed": seed,
        "intervals": {},
    }
    for key, values in out.items():
        q = np.quantile(values, [0.025, 0.16, 0.5, 0.84, 0.975])
        result["intervals"][key] = dict(zip(["q2p5", "q16", "q50", "q84", "q97p5"], map(float, q)))
    return result


def source_files(root: Path) -> dict[str, list[Path]]:
    return {
        "L64": [root / "configs_eta" / "L64_snf_b1.12.npz"],
        "L96": sorted((root / "configs_eta_v2").glob("L96_snf_b1.12_c*.npz")),
        "L128": sorted((root / "configs_eta_v2").glob("L128_snf_b1.12_c*.npz")),
    }


def load_external(root: Path) -> list[dict]:
    screening = json.loads((root / "eval_physics_L128.json").read_text(encoding="utf-8"))
    intermediate = json.loads((root / "physics_L128_bt1.120_g0.100.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "configs_eta_equaless_20260728" / "manifest.json").read_text(encoding="utf-8"))
    cell = screening["cells"]["bt1.120_g0.100"]
    long_run = manifest["volumes"]["128"]
    return [
        {
            "label": "screening_grid",
            "N": cell["SNF"]["N_samples"],
            "ESS_frac": cell["SNF"]["ESS_frac"],
            "checkpoint": cell["ckpt"],
            "source": str(root / "eval_physics_L128.json"),
        },
        {
            "label": "intermediate_validation",
            "N": intermediate["SNF"]["N_samples"],
            "ESS_frac": intermediate["SNF"]["ESS_frac"],
            "checkpoint": intermediate["ckpt"],
            "source": str(root / "physics_L128_bt1.120_g0.100.json"),
        },
        {
            "label": "long_independent_production",
            "N": long_run["N"],
            "ESS_abs": long_run["ESS_abs"],
            "ESS_frac": long_run["ESS_frac"],
            "checkpoint": long_run["checkpoint"],
            "source": str(root / "configs_eta_equaless_20260728" / "manifest.json"),
        },
    ]


def plot_prefix(records: dict, external: list[dict], outdir: Path) -> None:
    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8, "lines.linewidth": 1.5})
    colors = {"L64": "#0072B2", "L96": "#E69F00", "L128": "#D55E00"}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35))
    fields = [("ESS_frac", r"$\mathrm{ESS}/N$"), ("khat", r"$\widehat{k}$"), ("max_weight", r"$\max_i\,\widetilde w_i$")]
    for label, rec in records.items():
        x = np.array([r["N"] for r in rec["prefix"]])
        for ax, (field, ylabel) in zip(axes, fields):
            y = np.array([r[field] for r in rec["prefix"]])
            ax.plot(x, y, marker="o", ms=3.2, color=colors[label], label=fr"${label[1:]}$")
            ax.set_xscale("log")
            ax.set_xlabel("prefix size $N$")
            ax.set_ylabel(ylabel)
    for item in external[:2]:
        axes[0].scatter(item["N"], item["ESS_frac"], marker="x", s=30, color="#CC79A7", zorder=5)
    axes[0].set_yscale("log")
    axes[2].set_yscale("log")
    axes[1].axhline(0.7, color="0.4", ls="--", lw=1)
    axes[0].legend(frameon=False, ncol=3, loc="best")
    axes[0].text(0.03, 0.05, "independent L=128\nchecks: x", transform=axes[0].transAxes, color="#AA3377", fontsize=7)
    for tag, ax in zip(["(a)", "(b)", "(c)"], axes):
        ax.text(0.03, 0.95, tag, transform=ax.transAxes, va="top")
        ax.tick_params(direction="in", top=True, right=True)
    fig.tight_layout(pad=0.6, w_pad=0.8)
    fig.savefig(outdir / "fig_weight_tail_prefix.pdf", bbox_inches="tight")
    fig.savefig(outdir / "fig_weight_tail_prefix.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260809)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    records = {}
    rows = []
    for i, (label, paths) in enumerate(source_files(args.root).items()):
        if not paths or any(not path.exists() for path in paths):
            raise FileNotFoundError(label)
        logw = -load_w(paths)
        prefix = []
        for n in prefixes(len(logw)):
            rec = metrics(logw[:n])
            prefix.append(rec)
            rows.append({"dataset": label, **rec})
        terminal = metrics(logw)
        bootstrap = block_bootstrap(logw, args.block_size, args.n_boot, args.seed + i)
        records[label] = {
            "files": [{"path": str(p), "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in paths],
            "prefix": prefix,
            "terminal": terminal,
            "block_bootstrap": bootstrap,
        }
        print(f"{label}: N={terminal['N']} ESS/N={terminal['ESS_frac']:.6g} khat={terminal['khat']:.3f}", flush=True)
    external = load_external(args.root)
    result = {
        "definition": {
            "prefix_order": "stored generation order; files concatenated in lexical chunk order",
            "psis_tail_count": "ceil(min(0.2*N, 3*sqrt(N)))",
            "bootstrap": "contiguous generation-order block bootstrap",
            "interpretation": "external L128 points use independent production pools; they are not prefixes of the critical sequence",
        },
        "records": records,
        "external_L128_checks": external,
        "resources": {
            "elapsed_s": time.time() - started,
            "rss_bytes_at_write": psutil.Process(os.getpid()).memory_info().rss,
            "gpu_used": False,
        },
    }
    (args.outdir / "weight_tail_prefix_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (args.outdir / "weight_tail_prefix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_prefix(records, external, args.outdir)
    print(f"saved -> {args.outdir}", flush=True)
    return 0


if __name__ == "__main__":
    pass
