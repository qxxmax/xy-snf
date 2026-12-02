# SNF across U(1) -> SU(2) -> SU(3): first end-to-end training

Working notes / lab log. Companion to `theory/snf_sun_demo.tex`.
Driver: `xy_snf/sun_demo/train_sun_demo.py`. Results: `xy_snf/sun_demo/results_sun_demo.json`.

Status markers: `[done]`, `[running]`, `[todo]`. This file is written
incrementally so an interrupted attempt can resume from it.

---

## 0. Goal

The SU(2) and SU(3) equivariant geodesic transport layers
(`su2/transport_su2.py`, `su3/transport_su3.py`) were built and
correctness-tested but never trained. This is the first end-to-end SNF
training for all three groups on a common protocol, and the first
measurement of

    epsbar^2 := var(W) / (V d),   d = dim of the group manifold = 1, 3, 8,

together with the ratios epsbar^2(SU(2))/epsbar^2(U(1)) and
epsbar^2(SU(3))/epsbar^2(U(1)) for the non-equilibrium (NE, identity
transport) baseline and for the trained SNF.

Two theory agents independently conjectured that var(W) is linear in d at
matched per-degree-of-freedom accuracy, i.e. that these ratios should be
~1. We report what we measure.

---

## 1. Environment / constraints (fixed)

- Python: `C:\Users\mxq\miniconda3\envs\torch_env\python.exe` (the default
  `python` on PATH is a **CPU-only** torch 2.13 build - do not use it).
- One shared RTX 5090 Laptop (24463 MiB), typically ~10-11 GiB free and
  ~90% utilised by other people's jobs. Never terminate anything.
- Budget: peak VRAM <= 2500 MiB (`torch.cuda.max_memory_allocated`),
  host RAM <= 4 GiB, ~4 h total GPU wall clock.
- Every launch gated on `nvidia-smi memory.free >= 6000` via
  `snf_xy/vram_gate.py`; long runs go through
  `Start-Process -WindowStyle Hidden -RedirectStandardOutput`.
- New files only, under `xy_snf/sun_demo/` plus this file and
  `theory/snf_sun_demo.tex`; nothing existing is modified.

---

## 2. Equilibrium references already on disk (do not regenerate)

SU(2) PCM = O(4) sigma model, `su2/out*/su2_*.json`
(chain-jackknife errors; beta_ours = beta_O(4) = 2 beta_SU(2)):

| beta | L | xi_2nd | E | chi |
|---|---|---|---|---|
| 1.62 | 32 | 3.054(51) | 0.467029(64) | 20.81(16) |
| 1.80 | 32 | 4.642(68) | 0.522160(80) | 41.04(45) |
| 2.00 | 64 | 7.937(89) | 0.576910(269) | 100.10(87) |
| 2.20 | 128 | 13.621(283) | 0.622807(208) | 269.1(3.3) |

d ln xi / d beta: 2.33 (1.62->1.80), 2.68 (1.80->2.00), 2.70 (2.00->2.20).

SU(3) PCM, `su3/out/scan_*.json` (Cabibbo-Marinari heat bath + OR):

| beta | L | xi_2nd | E | chi |
|---|---|---|---|---|
| 4.05 | 24 | 1.8577(66) | 0.371891(38) | 9.156(12) |
| 4.50 | 30 | 3.0089(129) | 0.444109(29) | 19.102(39) |
| 4.80 | 32 | 4.4198(164) | 0.491213(35) | 35.17(10) |

d ln xi / d beta: 1.071 (4.05->4.50), 1.282 (4.50->4.80).

U(1)/XY has no stored xi(beta) table at the couplings we need, and the BKT
point beta_c ~ 1.12 must be avoided, so the U(1) window is fixed by a short
local-MC prescan at L = 16 (and cross-checked by a dedicated equilibrium run
at the chosen beta_t - this is the "short local-MC equilibrium check" the
task asks for).

---

## 3. Matching criterion (stated up front, with its limits)

We match, exactly and by construction:

- the volume (one L for all three groups),
- the anneal protocol: one ladder of `n_step` couplings, identical
  ordering of deterministic transport substeps and stochastic kernel
  applications, identical sweeps per step,
- the architecture size class (one transport layer per anneal step, one
  small conditioner per layer),
- the training budget (optimiser, era/epoch counts, learning-rate
  schedule, batch size) and the evaluation statistics,
- the NE baseline, which is the *same* path with the transport set to the
  identity, so NE and SNF are matched exactly.

We match, approximately, the physical state at the end of the anneal:
`xi_2nd(beta_t) / L ~ 0.2` for each group, with the window opened so that
`xi_2nd` grows by a factor ~3 across it.

**What cannot be matched.** There is no group-independent definition of
"the same per-degree-of-freedom accuracy". The three models have different
actions, different beta normalisations, different lattice artefacts at
xi/L ~ 0.2, and different kernel efficiencies. Matching xi/L fixes one
dimensionless number; it does not make the three anneals equally hard per
degree of freedom. Any ratio we quote is therefore a measurement at *this*
matching, not a universal constant.

---

## 4. Cost study (this is what shaped the design)

`sun_demo/bench_su3.py` -> `sun_demo/out/bench_su3.json`.

The blocking issue is `su3/transport_su3.py::sun_log_spectral`, which calls
`torch.linalg.eig` on batched 3x3 complex matrices.

- A previous attempt's probe measured **154 s** for 8192 matrices on the
  GPU versus **0.63 s** on the CPU: `torch.linalg.eig` on CUDA falls back
  to an unbatched path and is unusable here.
- Even the CPU number is fatal at production size: L=16, B=96 gives 24576
  matrices per checkerboard substep, x2 parities x n_step layers.

See section 5 for the resolution.

<!-- BENCH_RESULTS -->

---

## 5. Design decisions

<!-- DESIGN -->

---

## 6. Run log

<!-- RUNLOG -->

---

## 7. Results

<!-- RESULTS -->

---

## 8. Caveats

<!-- CAVEATS -->
