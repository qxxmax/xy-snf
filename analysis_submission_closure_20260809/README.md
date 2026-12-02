# Submission-closure analysis (2026-08-09)

This directory contains the minimal audits added before submission. Existing
checkpoints, production samples, and earlier analysis outputs are read-only.

## Completed without new GPU sampling

- `closure_reanalysis.py`: raw endpoint versus generalized-work reweighted
  observables for the common high-statistics `L=16,32,64`, `beta=1.12` cells.
- `map_exactness_audit.py`: production-checkpoint inverse, analytic Jacobian,
  determinant-sign, and O(2)-equivariance checks in double precision.
- `crooks_bar_sign_audit.json`: records the corrected BAR sign convention for
  the old development reverse path. That path is not production exactness
  evidence.

## Completed CPU free-energy audit

- `free_energy_ti_audit.py`: a 51-node forward/reverse thermodynamic integral
  for the production `L=16`, `1.02 -> 1.12` path. The stored NE and SNF
  Jarzynski estimates close against the independent integral at 1.46 and 1.89
  combined standard deviations, respectively.
- `validate_free_energy_audit.py`: independent reconstruction from the saved
  integration curve and the two source work arrays, including SHA-256 hashes.

## Prepared GPU audits

- `initial_ensemble_audit.py`: compares the production thermalization length
  with a four-times-longer local Metropolis-overrelaxation reference at three
  starting couplings and three volumes. It records drift, integrated
  autocorrelation estimates, and peak self GPU memory.
- `equal_wallclock_audit.py`: `L=32,64,128`, `1.02 -> 1.12` comparison at fixed
  raw count, equal wall time through more NE trajectories, and approximately
  equal per-trajectory time through additional NE annealing steps. It reports
  ESS/s, observable-specific time-times-variance, training provenance, and a
  break-even estimate.

Both GPU scripts enforce a 20 GiB peak self-allocation cap. They must be run
only after confirming that the CUDA device is not occupied by another user
task.

## Current manuscript integration

The raw/reweighted figure, numerical production-map audit, and free-energy
closure figure are included in the working manuscript:

`C:\Users\mxq\Desktop\eft\snfxy_restructured_multichannel_eta_20260730\snf_xy_intro_working_20260802.tex`

The canonical `snf_xy.tex` is unchanged. GPU-derived results are not inserted
until their JSON outputs and figures pass independent checks.
