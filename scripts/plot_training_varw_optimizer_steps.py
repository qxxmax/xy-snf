import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("XY_SNF_ROOT", "."))
CELLS = {
    16: "bt1.120_g0.200",
    32: "bt1.120_g0.100",
    64: "bt1.120_g0.100",
    128: "bt1.120_g0.100",
}


def main():
    fig, ax = plt.subplots(figsize=(5, 4))
    for L, cell in CELLS.items():
        path = SOURCE / f"matrix_retrain_L{L}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        history = data["cells"][cell]["O2"]["train_history"]
        n_epoch = int(data["config"]["N_epoch"])
        x = [(int(row["era"]) + 1) * n_epoch for row in history]
        y = [float(row["W_var"]) for row in history]
        ax.plot(x, y, lw=1.4, label=fr"$L={L}$")
    ax.set_yscale("log")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel(r"$\mathrm{var}(W)$")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "fig_app_train.pdf")
    fig.savefig(ROOT / "fig_app_train.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
