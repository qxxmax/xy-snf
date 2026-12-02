# Reproduction notebooks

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
| `reproduce_xy_snf_paper_runall.ipynb` | One Run All: rebuild tables/figures from archived JSON, assert `main.tex` digits. |
