# var(W) super-extensivity at the BKT endpoint -- one-page summary

Companion to `varw_criticality.tex` (input-able into the revtex4-2
manuscript). All numbers below are reproduced by the CPU-only scripts in
`gap_checks/` (`toy_ou_crossover.py`, `toy_two_channel.py`,
`xy_cpu_small.py`, `decompose_production.py`; outputs in `*.out`).

## The chain of the argument

1. **Exact identity.** For the production protocol (linear schedule
   `beta 1.02 -> 1.12`, `n_step = 64`, one compound sweep per step =
   1 checkerboard Metropolis + 2 overrelaxation sweeps, work
   `W = sum_l dbeta * E(x_{l-1})`),
   `var W = dbeta^2 sum_{l,l'} cov(E_l, E_{l'})`: the scaling of var W
   is the scaling of the two-time energy covariance of the driven chain.

2. **Static baseline (exact): alpha = 1.** With equilibrated,
   independent steps, `var W = (gap^2/n) V c_E`. At the BKT point the
   energy operator is marginal, dimension `x_eps = 2` (Kosterlitz 1974;
   Amit-Goldschmidt-Grinstein 1980), so `<ee>_c ~ r^-4 (logs)` is
   integrable, `c_E = C_v/beta^2` is finite (essential singularity only;
   the smooth C_v peak sits at `beta ~ 0.98 < beta_0`, Tobochnik-Chester
   1979). Repo check: `C_v(1.12; L) = 0.956/0.933/1.024/0.980` for
   L = 16/32/64/128 -- flat. Static mechanism cannot give alpha > 1.

3. **Stationary linear response: calibrated, then insufficient.**
   `var(W) n/V = gap^2 c_E Sigma_n`, `Sigma_n = 1 + (2/n) sum (n-k)
   rho_E(mk)` (OU toy: exact). Off criticality it is parameter-free and
   right: at `beta_tar = 1.25`, L = 128 it predicts var W = 8.98 vs
   measured 9.18 (2%). At `beta_tar = 1.12` the required
   `Sigma(L) = 8.5 -> 15.4` (L = 16 -> 128), but the kernel's windowed
   `tau_int,E = 3.59(10) -> 4.20(12)` gives only `Sigma_fast ~ 6.8 -> 7.9`.
   - Naive CSD route needs `z_E = 2(alpha-1) = 0.366(12)`; the measured
     windowed exponent is `z_E^eq = 0.075(45)`. **Refuted.**
   - Single-timescale fix needs `tau_E(128) ~ 7.7`, inside the estimator
     window, excluded at > 20 sigma.
   - Two-channel scan with the *exact production estimator* on synthetic
     data (`toy_two_channel.py`): tails with `tau_s <= 400` sweeps big
     enough are excluded (windowed tau would read >= 6); tails with
     `tau_s >~ 2000` sweeps are invisible to the pipeline (per-chain mean
     subtraction, 3000-sweep chains). Conclusion: the data force a
     **spectral gap** -- fast channel (tau ~ 4) + frozen channel
     (tau >> n*m = 64, in fact >~ 1e3).

4. **Mechanism: rate-limited freeze-out of the vortex channel.**
   Vortex-pair annihilation under local dynamics: `tau(ell) ~ A_v ell^2`
   (log-corrected; AHNS 1980, Yurke et al 1993, Bray-Briant-Jervis 2000,
   Jelic-Cugliandolo 2011). Scales `ell > ell_f = (n m / A_v)^(1/2)`
   cannot relax within the whole protocol; since
   `xi(beta_0 = 1.02) ~ 50-100 >= L` (Gupta-Baillie 1992; KT fit
   b = 1.776, Hasenbusch 2005), the frozen scales run up to L itself.
   Master formula:
   `var(W) n / V = gap^2 c_E [ (1-a) Sigma_fast + a n ]`,
   `a = a(L, t_w)` the frozen variance fraction. Extracted from data:
   `a_L = 0.026 -> 0.119` (L = 16 -> 128), fit
   `a = 0.044(5) ln(L / 10(2))`, i.e. `A_v ~ 0.6`,
   `tau(ell=128) ~ 1e4` sweeps. Reconstruction: alpha_eff = 1.187 vs
   measured 1.183(6); var W(128) = 40.3 vs 41.53(14).
   Supporting stored evidence: path-resolved `std(W)` grows with local
   exponent 1.32 (super-diffusive) at bt = 1.12 vs 0.87/0.93 at
   1.25/1.40 (`work_evo`); vortex density 0.0092 at beta = 1.12 gives
   ~150 carriers at L = 128 but ~2 at L = 16.

5. **Crossing series 0.85 -> 1.25 stays extensive -- same constants.**
   The frozen scale there is set by the *rate*, not by L (Kibble-Zurek:
   `rho_KZ ~ [tau_Q/ln tau_Q]^-1`, V-independent, Jelic-Cugliandolo
   2011), and in the ordered phase the energy channel is fast
   (`tau_E(1.25) = 3.1`, flat in L; free vortices anneal at the
   accelerated `(t/ln t)^(1/2)` rate). Budget: LR part 1.2 + KZ part
   ~1.1 vs measured 2.2-2.7 (var(W) n/V units); predicted n-drift +13%
   for n 64->256 vs measured +9%. Criticality of the low-T phase is NOT
   the discriminator; termination in the vortex-unbinding neighborhood is.

## Why alpha_SNF > alpha_NE (verdict)

Normalized to the same units, `Sigma_SNF = 2.2 -> 8.5` vs
`Sigma_NE = 8.5 -> 15.4`. The transport removes ~92% of the *fast*
(spin-wave) work noise at every L, but the critical excess passes
through untouched: excess_SNF/excess_NE = 1.00/0.90/0.90/1.02/1.13/1.06
across the six volumes. Same absolute excess on a 7x smaller baseline
=> larger log-slope; ratio must decay to 1 (measured 3.885 -> 1.811) and
the exponents must converge (last-pair slope difference 0.05(3)).

Ranking: **(ii) confirmed as phenomenology** (interpolation between a
reduced-variance regime and the NE critical envelope; ratio saturates at
1, exponents converge asymptotically). **(i) is the cause of (ii)**,
sharpened: the per-step map is perturbative (|Z| <= 0.24), smooth,
O(2)-equivariant, receptive field ~ 2 lattice units -- it can track the
Gaussian spin-wave shift but cannot create/annihilate/transport vortices
(topological obstruction), so it cannot touch the frozen channel.
**(iii) excluded as driver**: log J is a sum of bounded local
O(2)-invariant terms coupling to the marginal singlet sector => var(logJ)
extensive up to logs; empirically the SNF excess equals the NE excess,
which contains no Jacobian at all.
Decomposition test: `Flow.__call__` already returns per-sample
(w, st, Q, logJ); `collect_W` discards them and the npz dumps store only
totals. A sampling-only rerun from stored checkpoints saving
`A = st - s0 - Q` and `logJ` per sample (~1e2 s per volume on the
production GPU, no training) yields var(A), var(logJ), cov -- predicted:
var(logJ) ~ V^(1.0-1.05), all critical growth in var(A).

## Predictions (falsifiable, from the fitted master formula)

- **(a) m: 1 -> 2 at fixed n = 64 (cheap).** var W falls at every L
  (x0.48 at L=16, x0.68 at L=128) but **alpha_NE rises to ~1.27(3)**
  (fast part halves, frozen part only shrinks via ell_f ~ sqrt(m)).
  Naive CSD predicts alpha falls toward 1. Sharpest discriminator.
- **(b) n: 64 -> 256 at fixed m (staged 22 h run).** Off criticality
  var W -> var W/4 (verified +-10%). At beta_tar = 1.12, L = 128:
  var W -> 0.48(6) var W only, i.e. var(W) n/V rises x1.9;
  alpha_NE(n=256) ~ 1.38(5). Extensive 1/n law restored only when
  n m >~ A_v L^2 ~ 1e4 sweeps: budget must scale like V.
- **(c) Receptive field (running, fixed |Z| budget).** Critical excess
  untouched: alpha_SNF(sh4) = alpha_SNF(base) within 0.03; var ratio
  sh4/base -> 1 at L >= 64; any small-L fast-baseline gain would *raise*
  alpha_SNF. A significant L >= 96 reduction at fixed budget would
  falsify the topological reading of (i).
- **(d) Gap 0.10 -> 0.05 (1.07 -> 1.12).** var W -> 0.22(1) x, alpha
  unchanged within 0.02 (frozen weight depends on (L, t_w), not gap),
  conditional on xi(beta_0') >~ L (marginal at L = 128).

Decisive direct measurements: (1) two-time C(l,l') along the path:
normalized plateau = a(L), predicted ~ 0.044 ln(L/10); (2) equilibrium
rho_E(t) at beta = 1.02, L = 128 out to t ~ 2e4 sweeps: predicted slow
tail, weight ~ 0.1, tau ~ 1e3-1e4 (invisible to current windows).

## What remains assumed

- Two-channel split with a frozen fraction (modeled; data-constrained).
- Log-uniform slow spectral weight (kappa constant beyond L = 128):
  motivated by BKT marginality, not derived; kappa = 0.044(5) is the one
  fitted number.
- tau(ell) = A_v ell^2 (log-corrected) for the slow channel: literature
  (verified refs), consistent with ell_f ~ 10 at t_w = 64.
- Path-average c_E from their_mc grids (+-10%); xi(1.02) ~ 50-100
  (literature fit) -- affects only the conditionality of (d).
- KZ-vs-LR split of the crossing-series budget (order of magnitude,
  +-30%).
- Equilibrium-tail vs driven-inheritance origin of the frozen weight is
  left open (does not change var W; discriminated by the two direct
  measurements above).

Reference note: no "Bhattacharjee et al." publication on BKT critical
dynamics could be verified (search 2026-08-13); the canonical
local-dynamics references used instead are AHNS 1980, Yurke et al 1993,
Bray-Briant-Jervis 2000, Jelic-Cugliandolo 2011. All citations in the
tex were verified against journal/volume/page this date.
