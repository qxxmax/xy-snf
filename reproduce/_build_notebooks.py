#!/usr/bin/env python3
"""Assemble self-contained reproduction notebooks from the existing xy_snf sources.

No logic changes. Internal `snf_xy` / relative imports are dropped because
every name already lives in the notebook namespace. Third-party imports stay
exactly those already used by the source files (numpy, torch; scipy only in
the full analysis cell). su2/su3/sun_demo/staging are not included.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(r"D:\thermohmcsnf2d\xy_snf")
OUT = ROOT / "reproduce"
PAPER = Path(r"C:\Users\mxq\Desktop\xy_snf_prd") / "reproduce"

DROP = (
    "from .",
    "from snf_xy",
    "import snf_xy",
    "sys.path.insert",
    "sys.path.append",
)


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def strip_internal(src: str, replacements: tuple[tuple[str, str], ...] = ()) -> str:
    keep = []
    skipping = False
    for line in src.splitlines(True):
        s = line.lstrip()
        if skipping:
            if ")" in line:
                skipping = False
            continue
        if any(s.startswith(p) for p in DROP):
            if "(" in line and ")" not in line:
                skipping = True
            continue
        for a, b in replacements:
            line = line.replace(a, b)
        keep.append(line)
    text = "".join(keep)
    text = re.sub(r"\nif __name__ == ['\"]__main__['\"]:\n    main\(\)\n?\Z", "\n", text)
    return text.rstrip() + "\n"


def cut_before(src: str, marker: str) -> str:
    i = src.find(marker)
    return src if i < 0 else src[:i]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    }


def _lines(text: str) -> list[str]:
    if text.endswith("\n"):
        text = text[:-1]
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def notebook(cells: list[dict]) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": cells,
    }


def write_nb(path: Path, cells: list[dict]) -> None:
    """Write a VS Code / Jupyter-openable notebook: LF newlines + cell ids."""
    import uuid
    import nbformat
    from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

    path.parent.mkdir(parents=True, exist_ok=True)
    nb_cells = []
    for c in cells:
        src = "".join(c["source"]) if isinstance(c.get("source"), list) else c.get("source", "")
        cid = uuid.uuid4().hex[:8]
        if c["cell_type"] == "markdown":
            cell = new_markdown_cell(src)
        else:
            cell = new_code_cell(src)
        cell["id"] = cid
        nb_cells.append(cell)
    nb = new_notebook(
        cells=nb_cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "pygments_lexer": "ipython3",
            },
        },
    )
    # Windows default text IO writes CRLF; that makes VS Code open .ipynb as JSON.
    with path.open("w", encoding="utf-8", newline="\n") as f:
        nbformat.write(nb, f)
    print(f"wrote {path}  ({path.stat().st_size} bytes, {len(nb_cells)} cells)")


CORE_SETUP = r'''import math, os, time, json, glob
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float32
torch.set_default_dtype(dtype)

def _xy_snf_root():
    """Locate the xy_snf tree even if the Jupyter cwd is the workspace root D:\\."""
    starts = []
    for key in ("__vsc_ipynb_file__", "__session__"):
        nb = globals().get(key)
        if nb:
            starts.append(Path(str(nb)).resolve().parent)
            break
    starts.append(Path.cwd().resolve())
    seen = set()
    for start in starts:
        cur = start
        while True:
            if cur in seen:
                break
            seen.add(cur)
            if (cur / "snf_xy").is_dir() and (cur / "matrix_o2.py").is_file():
                return str(cur)
            if cur.name == "reproduce" and (cur.parent / "snf_xy").is_dir():
                return str(cur.parent)
            if cur.parent == cur:
                break
            cur = cur.parent
    fallback = Path(r"D:\thermohmcsnf2d\xy_snf")
    if (fallback / "snf_xy").is_dir():
        return str(fallback)
    raise FileNotFoundError(
        "cannot find xy_snf (need snf_xy/ and matrix_o2.py). cwd=%s" % Path.cwd()
    )

ROOT = _xy_snf_root()
print("device =", device, "| torch", torch.__version__)
print("cwd    =", os.getcwd())
print("ROOT   =", ROOT)
'''

MC_LOCAL = cut_before(read("snf_xy/mc_local.py"), "@torch.no_grad()\ndef local_reference")

MATRIX = strip_internal(
    read("matrix_o2.py"),
    replacements=(("fw.make_NED", "make_NED"), ("fw.make_SNF", "make_SNF")),
)
# matrix_o2 still has a top-level argparse main; keep train_eval / collect_W.
# Drop the argparse main from the library cell so the notebook is not executed
# as a CLI script on import-by-paste.
MATRIX_LIB = cut_before(MATRIX, "def main():")

EVAL = strip_internal(
    read("eval_physics.py"),
    replacements=(("fw.make_SNF", "make_SNF"), ("fw.make_NED", "make_NED")),
)
EVAL_LIB = cut_before(EVAL, "def main():")

LOADING = strip_internal(read("snf_xy/loading.py"))
LOADING = LOADING.replace(
    "dtype=torch.float32, root='.', n_or=2):",
    "dtype=torch.float32, root=None, n_or=2):",
)
LOADING = LOADING.replace(
    "    path = find_checkpoint(L, beta_tar, gap, method=method, root=root)\n",
    "    if root is None:\n"
    "        root = ROOT\n"
    "    path = find_checkpoint(L, beta_tar, gap, method=method, root=root)\n",
)

ETA = strip_internal(read("eta_channels.py"))
ETA_LIB = cut_before(ETA, "def main():")  # skip matplotlib figure writer inside main

REF_CA = strip_internal(read("ref_chain_aware.py"))
REF_LIB = cut_before(REF_CA, "def main(")
REF_LIB = REF_LIB.replace(
    "HERE = os.path.dirname(os.path.abspath(__file__))",
    "HERE = ROOT",
)


def mini_cells() -> list[dict]:
    return [
        md(r"""# L=16 SNF, 2D XY

Code is pasted from `snf_xy/`, `matrix_o2.py`, and `eval_physics.py`. Same functions, one namespace, no `import snf_xy`.

Default run: $L=16$, $\beta:0.90\to 1.00$, $\Delta\beta=0.10$, $n_{\rm step}=64$, O(2) map with shells NN1+NN4. That is a 25-cell screening row ($N=4096$): SNF ESS/$N=0.8311$. The notebook uses a smaller $N$ so it finishes on a laptop.

The high-statistics $L=16$ ensemble in the paper is a different production: $N=100352$, ESS $=93321$, ESS/$N=0.9299$ at $\beta=1.12$. The 25-cell corner $0.72\to 1.12$ ($\Delta\beta=0.40$) is the hard $L=16$ cell (SNF ESS/$N=0.1290$); set `bt, gap = 1.12, 0.40` below to run it.

Imports: `math`, `os`, `time`, `json`, `glob`, `numpy`, `torch`.
"""),
        code(CORE_SETUP),
        md("## 1. Physics (`snf_xy/physics.py`)"),
        code("# === snf_xy/physics.py ===\n" + strip_internal(read("snf_xy/physics.py"))),
        md("## 2. Stochastic kernel (`snf_xy/montecarlo.py`)"),
        code("# === snf_xy/montecarlo.py ===\n" + strip_internal(read("snf_xy/montecarlo.py"))
             + "\ninit_update_heatbath = init_update\n"),
        md("## 3. Local Metropolis + overrelaxation (`snf_xy/mc_local.py`)"),
        code("# === snf_xy/mc_local.py (local_reference omitted: it imported runners) ===\n"
             + strip_internal(MC_LOCAL)),
        md("## 4. Wolff reference (`snf_xy/wolff.py`)"),
        code("# === snf_xy/wolff.py ===\n" + strip_internal(read("snf_xy/wolff.py"))),
        md("## 4b. NN1 map (`snf_xy/smearing.py`)"),
        code("# === snf_xy/smearing.py ===\n" + strip_internal(read("snf_xy/smearing.py"))),
        md("## 5. O(2) circle transport (`snf_xy/smearing_o2.py`)"),
        code("# === snf_xy/smearing_o2.py ===\n" + strip_internal(read("snf_xy/smearing_o2.py"))),
        md("## 6. SNF container (`snf_xy/flow.py`)"),
        code("# === snf_xy/flow.py ===\n" + strip_internal(read("snf_xy/flow.py"))),
        md("## 7. Train / ESS (`matrix_o2.py` helpers)"),
        code("# === matrix_o2.py (train_eval, collect_W, ess_from_W) ===\n" + MATRIX_LIB),
        md("## 8. Observables (`eval_physics.py` helpers)"),
        code("# === eval_physics.py (snf_observables, wolff_reference, load_flow_from_ckpt) ===\n" + EVAL_LIB),
        md(r"""## 9. Run one $L=16$ cell

Same map and $n_{\rm step}=64$ as the paper. `PRODUCTION = False` uses a short train so the cell finishes; `True` uses the screening counts (`N_era=25`, `N_epoch=6`, `batch=96`, `n_meas=32`, `pool=256`).

Default `bt, gap = 1.00, 0.10` is the $0.90\to 1.00$ row (paper SNF ESS/$N=0.8311$). For the hard $1.12$ corner use `1.12, 0.40` (paper SNF ESS/$N=0.1290$).
"""),
        code(r'''# L=16, 0.90 -> 1.00, n_step=64, O2 vs NE. Hard cell: bt, gap = 1.12, 0.40
PRODUCTION = False

L = 16
bt, gap = 1.00, 0.10
b0 = bt - gap
n_step, smearing_steps, n_or = 64, 2, 2
shells, rho_max, base_lr = "NN1,NN4", 0.24, 3e-3

if PRODUCTION:
    N_era, N_epoch, batch, pool, n_meas = 25, 6, 96, 256, 32
    n_therm = max(800, 30 * L)
    wolff_pool, wolff_n_meas = 512, 200
else:
    N_era, N_epoch, batch, pool, n_meas = 4, 3, 16, 32, 4
    n_therm = 80
    wolff_pool, wolff_n_meas = 64, 20

args = SimpleNamespace(
    n_step=n_step, smearing_steps=smearing_steps, n_or=n_or,
    batch=batch, N_era=N_era, N_epoch=N_epoch, base_lr=base_lr,
    rho_max=rho_max, shells=shells, kernel="local", n_meas=n_meas,
    full_metrics=False, wdump_dir=None,
)

action = XYAction(2)
masks = checkerboard_masks(L, L, device, dtype)
delta0 = min(math.pi, 2.0 / max(b0, 0.2))
print(f"thermalize prior pool B={pool} L={L} beta0={b0:.3f} n_therm={n_therm} ...", flush=True)
t0 = time.time()
pool_x = local_thermalize(pool, L, b0, 1.0, device, dtype, n_therm=n_therm, n_or=2)
print(f"  ready in {time.time()-t0:.1f}s")
refresh = lambda pl, b: local_sweep(pl, b, 1.0, delta0, masks, n_or=1)
betas = torch.linspace(b0 + gap / n_step, bt, n_step, device=device, dtype=dtype)

ckpt_dir = os.path.join(ROOT, "reproduce", "ckpts_L16_min")
print("ckpt_dir =", ckpt_dir)
out = {}
for method in ("NE", "O2"):
    print(f"\n--- {method} ---", flush=True)
    res, pool_x = train_eval(
        method, action, pool_x, betas, b0, refresh, args, device, dtype, L,
        ckpt_dir=ckpt_dir, cell_key=f"bt{bt:.3f}_g{gap:.3f}",
    )
    out[method] = res
    print(f"  ESS/N = {res['ESS_frac']:.4f}   var W = {res['W_var']:.4f}   "
          f"<W> = {res['W_mean']:.3f}   N = {res['n_samples']}")

if out["NE"]["W_var"] > 0:
    print(f"\nvarW gain (NE/O2) = {out['NE']['W_var']/out['O2']['W_var']:.2f}")
    print(f"ESS  gain (O2/NE) = {out['O2']['ESS_frac']/max(out['NE']['ESS_frac'], 1e-12):.2f}")
'''),
        md(r"## 10. Observables vs Wolff (same $L=16$ cell)"),
        code(r'''# Reweighted observables on the just-trained O2 flow, plus a small Wolff reference.
update = init_update_local(L, L, device, dtype, n_or=n_or)
flow_ne = make_NED(betas, action, update, device)

def sf():
    return XYStoutSmearingO2(L, L, 2, device, dtype, smearing_steps=smearing_steps,
                             shells=tuple(shells.split(",")), rho_max_total=rho_max)

ckpt_path = os.path.join(ckpt_dir, f"snf_O2_local_L{L}_bt{bt:.3f}_g{gap:.3f}.pt")
flow_snf, sd = load_flow_from_ckpt(ckpt_path, action, betas, update, device, dtype)

print("Eval NE ...", flush=True)
res_ne, pool_x = snf_observables(flow_ne, pool_x, action, b0, bt, refresh, n_meas, batch)
print(f"  ESS/N={res_ne['ESS_frac']:.4f}  E/V={res_ne['energy']:.4f}  |m|={res_ne['mag']:.4f}  chi={res_ne['chi']:.3f}")

print("Eval SNF ...", flush=True)
res_snf, pool_x = snf_observables(flow_snf, pool_x, action, b0, bt, refresh, n_meas, batch)
print(f"  ESS/N={res_snf['ESS_frac']:.4f}  E/V={res_snf['energy']:.4f}  |m|={res_snf['mag']:.4f}  chi={res_snf['chi']:.3f}")

print("Wolff reference ...", flush=True)
ref = wolff_reference(L, bt, 1.0, device, dtype, pool=wolff_pool, n_meas=wolff_n_meas)
print(f"  E/V={ref['energy']:.4f}  |m|={ref['mag']:.4f}  chi={ref['chi']:.3f}")
'''),
        md(r"""## 11. Paper ESS at $L=16$

25-cell screening, $N=4096$ (appendix performance table):

| $\beta_0\to\beta_{\rm tar}$ | $\Delta\beta$ | NE ESS/$N$ | SNF ESS/$N$ | gain |
|---|---|---|---|---|
| $0.70\to 0.80$ | 0.10 | 0.6085 | 0.8918 | 1.5 |
| $0.90\to 1.00$ | 0.10 | 0.5517 | 0.8311 | 1.5 |
| $0.80\to 1.00$ | 0.20 | 0.0513 | 0.4710 | 9.2 |
| $0.72\to 1.12$ | 0.40 | 0.0087 | 0.1290 | 14.8 |

High-statistics $\beta=1.12$ sequence ($N=100352$): SNF ESS $=93321$, ESS/$N=0.9299$; matched NE-MCMC ESS/$N=0.767$. A short notebook run will not reproduce those digits.
"""),
        code(r'''json_path = os.path.join(ROOT, "eval_physics_L16.json")
if os.path.isfile(json_path):
    data = json.loads(open(json_path, encoding="utf-8").read())
    print(f"{'cell':<18s}{'NE ESS/N':>12s}{'SNF ESS/N':>12s}{'gain':>8s}")
    for key, cell in data["cells"].items():
        ne, snf = cell["NE"]["ESS_frac"], cell["SNF"]["ESS_frac"]
        print(f"{key:<18s}{ne:12.4f}{snf:12.4f}{snf/max(ne,1e-12):8.1f}")
else:
    print("eval_physics_L16.json not under ROOT")
'''),
    ]


def full_cells() -> list[dict]:
    catalog = r"""## Other files

Plot and queue scripts stay on disk (`scripts/`, `make_all_figures.py`, `sample_and_save.py`). `su2/`, `su3/`, `sun_demo/`, and `staging_next_experiments/` are not this paper.

This notebook has: `snf_xy/{physics,montecarlo,mc_local,wolff,smearing,smearing_o2,flow,loading}.py`, `matrix_o2.py`, `eval_physics.py`, `eta_channels.py` (fits and PSIS), `ref_chain_aware.py` (estimators).
"""
    return [
        md(r"""# Full XY SNF reproduction

Same production modules as on disk, pasted in order. No `import snf_xy`. Run the library cells once, top to bottom.

25-cell training and $L=128$ sampling are GPU-days; `RUN_*` flags default to off. Analysis cells read stored JSON/NPZ when those files sit under `ROOT`.

Imports: `numpy`, `torch`. The $\eta$ cell also uses `scipy.optimize`, as in `eta_channels.py`.
"""),
        code(CORE_SETUP),
        md("## A. Core library"),
        md("### A1. `snf_xy/physics.py`"),
        code("# === snf_xy/physics.py ===\n" + strip_internal(read("snf_xy/physics.py"))),
        md("### A2. `snf_xy/montecarlo.py`"),
        code("# === snf_xy/montecarlo.py ===\n" + strip_internal(read("snf_xy/montecarlo.py"))
             + "\ninit_update_heatbath = init_update\n"),
        md("### A3. `snf_xy/mc_local.py`"),
        code("# === snf_xy/mc_local.py ===\n" + strip_internal(MC_LOCAL)),
        md("### A4. `snf_xy/wolff.py`"),
        code("# === snf_xy/wolff.py ===\n" + strip_internal(read("snf_xy/wolff.py"))),
        md("### A5. `snf_xy/smearing.py` (NN1 map)"),
        code("# === snf_xy/smearing.py ===\n" + strip_internal(read("snf_xy/smearing.py"))),
        md("### A6. `snf_xy/smearing_o2.py`"),
        code("# === snf_xy/smearing_o2.py ===\n" + strip_internal(read("snf_xy/smearing_o2.py"))),
        md("### A7. `snf_xy/flow.py`"),
        code("# === snf_xy/flow.py ===\n" + strip_internal(read("snf_xy/flow.py"))),
        md("### A8. `snf_xy/loading.py`"),
        code("# === snf_xy/loading.py ===\n" + LOADING),
        md("## B. 25-cell matrix (`matrix_o2.py`)"),
        code("# === matrix_o2.py ===\n" + MATRIX_LIB),
        md(r"""### B-run (off)

$L=16$ screening CLI:

```text
python matrix_o2.py --L 16 --n_step 64 --smearing_steps 2 --n_or 2
    --methods NE,O2 --kernel local --batch 96 --pool 384 --n_meas 30
    --N_era 25 --N_epoch 6 --out matrix_o2_L16.json --ckpt_dir ckpts_matrix_L16
```

Leave `RUN_MATRIX = False` unless you mean to retrain.
"""),
        code(r'''RUN_MATRIX = False
if RUN_MATRIX:
    args = SimpleNamespace(
        device=device, L=16,
        beta_tars="0.80,1.00,1.12",
        gaps="0.40,0.20,0.10",
        n_step=64, smearing_steps=2, n_or=2, batch=96, pool=384, n_meas=30,
        N_era=25, N_epoch=6, base_lr=3e-3, rho_max=0.24, shells="NN1,NN4",
        methods="NE,O2", kernel="local",
        out=os.path.join(ROOT, "reproduce", "matrix_o2_L16_rerun.json"),
        ckpt_dir=os.path.join(ROOT, "reproduce", "ckpts_matrix_L16_rerun"),
        full_metrics=False, autocorr_sweeps=2000, autocorr_chains=64,
        autocorr_seq=400, work_evo_points=16, wdump_dir=None,
    )
    # Reuse matrix_o2.main by reconstructing it from the argparse block if needed.
    # Direct call: paste the loop from matrix_o2.main here is avoided; run the CLI.
    print("Set RUN_MATRIX and use the CLI command in the markdown cell.")
else:
    print("RUN_MATRIX = False (no retraining).")
'''),
        md("## C. Observable evaluation (`eval_physics.py`)"),
        code("# === eval_physics.py ===\n" + EVAL_LIB),
        md(r"""### C-run: stored $L=16$ checkpoint

Looks for `ckpts_matrix_L16/snf_O2_L16_bt1.120_g0.400.pt` (hard 25-cell corner, SNF ESS/$N=0.1290$). Skip if the file is missing.
"""),
        code(r'''RUN_EVAL_CKPT = True
ckpt = os.path.join(ROOT, "ckpts_matrix_L16", "snf_O2_L16_bt1.120_g0.400.pt")
if RUN_EVAL_CKPT and os.path.isfile(ckpt):
    L, b0, bt, n_step = 16, 0.72, 1.12, 64
    n_meas, batch = 4, 32
    action = XYAction(2)
    update = init_update_local(L, L, device, dtype, n_or=2)
    masks = checkerboard_masks(L, L, device, dtype)
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))
    pool_x = local_thermalize(64, L, b0, 1.0, device, dtype, n_therm=80, n_or=2)
    refresh = lambda pl, b: local_sweep(pl, b, 1.0, delta0, masks, n_or=1)
    betas = torch.linspace(b0 + (bt - b0) / n_step, bt, n_step, device=device, dtype=dtype)
    flow_snf, sd = load_flow_from_ckpt(ckpt, action, betas, update, device, dtype)
    print("loaded", ckpt, "method", sd.get("method"), "shells", sd.get("shells"))
    res_snf, pool_x = snf_observables(flow_snf, pool_x, action, b0, bt, refresh, n_meas, batch)
    print(f"SNF ESS/N={res_snf['ESS_frac']:.4f}  varW={res_snf['W_var']:.3f}  "
          f"E/V={res_snf['energy']:.4f}  |m|={res_snf['mag']:.4f}")
else:
    print("checkpoint not found or RUN_EVAL_CKPT=False; skip live eval.")
json_path = os.path.join(ROOT, "eval_physics_L16.json")
if os.path.isfile(json_path):
    cell = json.loads(open(json_path, encoding="utf-8").read())["cells"]["bt1.120_g0.400"]
    print("stored SNF ESS/N", cell["SNF"]["ESS_frac"], "varW", cell["SNF"]["W_var"])
'''),
        md(r"## D. PSIS and multi-channel $\eta$ (`eta_channels.py`)"),
        code("# scipy is the only extra third-party name, copied from eta_channels.py\n"
             "from scipy.optimize import curve_fit\n\n"
             "# === eta_channels.py (fits + PSIS; figure writer omitted) ===\n"
             + ETA_LIB),
        md(r"### D-run: PSIS $\widehat{k}$ from stored `configs_eta` / `configs_eta_v2`"),
        code(r'''npz_candidates = [
    os.path.join(ROOT, "configs_eta_v2", "L16_snf_b1.12_c000.npz"),
    os.path.join(ROOT, "configs_eta", "L16_snf_b1.12.npz"),
]
npz = next((p for p in npz_candidates if os.path.isfile(p)), None)
if npz is None:
    print("no L=16 stored trajectories; skip khat.")
else:
    with np.load(npz) as d:
        W = np.asarray(d["W"])
    logw = -W
    k = psis_khat(logw)
    lw = logw - logw.max()
    we = np.exp(lw); we /= we.sum()
    ess = float((we.sum() ** 2) / (we ** 2).sum() / len(W))
    print(f"{os.path.basename(npz)}  N={len(W)}  ESS/N={ess:.5f}  khat(20% tail)={k:.3f}")
    print("note: the manuscript uses M=min(0.2N, 3 sqrt(N)) for the reported k-hat, not a fixed 20% tail.")
'''),
        md("## E. Chain-aware references (`ref_chain_aware.py` estimators)"),
        code("# === ref_chain_aware.py ===\n" + REF_LIB),
        md(catalog),
        md(r"""## Protocol (production)

| quantity | value |
|---|---|
| $n_{\mathrm{step}}$ | 64 |
| smearing substeps | 2 |
| shells | NN1, NN4 |
| $\rho_{\max}$ | 0.24 |
| inner kernel | local Metropolis + 2 overrelaxation |
| 25-cell $L=16$ | $N=4096$ |
| high-stat $L=16$ at $\beta=1.12$ | $N=100352$, ESS $=93321$, ESS/$N=0.9299$ |
| working point | $\beta=1.12$ (not a new $T_{\mathrm{BKT}}$) |
| PSIS gate | $\widehat{k}=0.7$; quoted FSS uses $L\le 96$ |

CLI flags: `eval_physics_L16.json` `config` and `matrix_o2.py` defaults.
"""),
    ]


def main():
    write_nb(OUT / "reproduce_xy_snf_L16_min.ipynb", mini_cells())
    write_nb(OUT / "reproduce_xy_snf_full.ipynb", full_cells())
    readme = r"""# Reproduction notebooks

Two notebooks. They paste the XY production modules; they do not `import snf_xy`.

| file | what it does |
|---|---|
| `reproduce_xy_snf_L16_min.ipynb` | Train and eval one $L=16$ cell. Default is $0.90\to 1.00$ (paper SNF ESS/$N=0.8311$). |
| `reproduce_xy_snf_full.ipynb` | Same library plus loader, 25-cell helpers, `eval_physics`, PSIS/eta fits, chain-aware estimators. Heavy jobs: `RUN_* = False`. |

`ROOT` is the `xy_snf` tree (`snf_xy/` + `matrix_o2.py`). The setup cell finds it from the notebook path, then walks parents, then falls back to `D:\\thermohmcsnf2d\\xy_snf`. It does not assume the Jupyter cwd is `reproduce/`.

```text
jupyter notebook reproduce_xy_snf_L16_min.ipynb
```

Imports: numpy, torch. Full notebook also uses scipy.optimize (`eta_channels.py`).
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    if PAPER.parent.is_dir():
        PAPER.mkdir(parents=True, exist_ok=True)
        for name in ("reproduce_xy_snf_L16_min.ipynb", "reproduce_xy_snf_full.ipynb", "README.md"):
            (PAPER / name).write_bytes((OUT / name).read_bytes())
            print(f"copied {PAPER / name}")


if __name__ == "__main__":
    main()
