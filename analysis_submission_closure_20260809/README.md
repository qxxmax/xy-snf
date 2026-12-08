# Closure analyses

- `scripts/closure_reanalysis.py`: raw endpoint versus generalized-work reweighted observables (L = 16, 32, 64, beta = 1.12).
- `scripts/map_exactness_audit.py`: inverse, analytic Jacobian, determinant sign and O(2) equivariance of the trained maps in double precision.
- `scripts/free_energy_ti_audit.py`, `scripts/validate_free_energy_audit.py`: thermodynamic-integration check of the Jarzynski free-energy estimates (L = 16, 1.02 -> 1.12).
- `scripts/initial_ensemble_audit.py`: thermalization-length check against a four times longer local reference.
- `scripts/equal_wallclock_audit.py`: comparison at fixed raw count and at equal wall time (L = 32, 64, 128).
