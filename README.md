# xy-snf

O(2)-equivariant stochastic normalizing flows (NE-MCMC + learned O(2) smearing layers) for the 2D XY model.

Code, theory notes and paper source only. Checkpoints (`ckpts*/`), configurations (`configs_eta*/`), saved samples and large `.npz/.pt` files stay local in `E:/thermohmcsnf2d/xy_snf`.

## Layout
- `snf_xy/`: core package (flow, O(2) smearing, local/Wolff kernels, physics observables, Γ-method `uwerr`)
- top-level `*.py`: training, evaluation, scans, analysis and figure scripts (`main_snf_xy.py`, `run_eval_all.py`, `span_smc.py`, `make_prd_figures.py`, ...)
- `reproduce/`: reproduction notebooks and `paper_runall.py`
- `theory/`: notes (sector tail, Var(W) criticality, cluster obstruction, SU(2)/SU(N) transport)
- `su2/`, `su3/`, `sun_demo/`: SU(N) extensions
- `phi4_snf/`: phi^4 appendix code
- `paper/`: PRD manuscript source + compiled `main.pdf`
- `figures_prd/`: figure tables and README (data source per figure)
- `their_mc/`: external MC reference notebooks

Python env: Windows conda `torch_env`.
