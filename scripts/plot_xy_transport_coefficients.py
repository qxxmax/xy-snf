from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    raw = np.stack([state["flow_state"][f"layers.{2 * i}.raw"].detach().cpu().numpy() for i in range(64)])
    limits = np.asarray([0.24 / (2 * 4), 0.24 / (2 * 8)])
    rho = np.tanh(raw) * limits
    labels = [r"$s=1,e=0$", r"$s=1,e=1$", r"$s=2,e=0$", r"$s=2,e=1$"]
    panels = [rho[:, :, :, k].reshape(64, 4).T * 1e4 for k in range(2)]
    vmax = max(float(np.abs(panel).max()) for panel in panels)
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.8})
    fig, axes = plt.subplots(2, 1, figsize=(4.3, 2.25), sharex=True)
    for ax, panel, shell in zip(axes, panels, ["NN1", "NN4"]):
        im = ax.imshow(panel, aspect="auto", origin="upper", cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=(0.5, 64.5, 3.5, -0.5))
        ax.set_yticks(range(4), labels)
        ax.set_ylabel(shell)
        ax.tick_params(direction="in", top=True, right=True)
    axes[-1].set_xlabel("annealing step $l$")
    axes[-1].set_xticks([1, 16, 32, 48, 64])
    cbar = fig.colorbar(im, ax=axes, pad=0.02, fraction=0.035)
    cbar.set_label(r"$\rho_{k,l,s,e}\;(10^{-4})$")
    fig.subplots_adjust(left=0.23, right=0.86, bottom=0.18, top=0.98, hspace=0.12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".png"), dpi=240, bbox_inches="tight")
    plt.close(fig)
    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "parameter_shape": list(rho.shape),
        "parameter_count": int(rho.size),
        "rho_limits": limits.tolist(),
        "shells": {
            name: {"min": float(rho[..., k].min()), "mean": float(rho[..., k].mean()), "max": float(rho[..., k].max())}
            for k, name in enumerate(["NN1", "NN4"])
        },
    }
    args.summary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
