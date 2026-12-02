# Sector origin of the L=128 weight tail: working notes

Companion files: `sector_tail.tex` (theory + measurement writeup, revtex4-2
fragment), `sector_tail_note.tex` (standalone wrapper),
`sector_tail_numbers.tex` (auto-generated measured numbers; copied from
`../sector_analysis/out/`). Analysis code: `xy_snf/sector_analysis/`.

Goal: close the manuscript's last open physics sentence (Sec. "Rare-weight
resolution at L=128"): is the heavy importance-weight tail at L=128,
beta=1.12 of spin-wave, vortex, or winding-sector origin?

## Conventions

- wrap(a) in [-pi, pi); dx[r,c] = wrap(theta[r,c+1]-theta[r,c]),
  dy[r,c] = wrap(theta[r+1,c]-theta[r,c]).
- Plaquette vorticity q_p = (dx[r,c] + dy[r,c+1] - dx[r+1,c] - dy[r,c])/2pi,
  integer in {-1,0,+1}. Torus identity: sum_p q_p = 0.
- Row/column windings W_x(r) = sum_c dx / 2pi, W_y(c) = sum_r dy / 2pi
  (exact integers). Config label: median over rows / columns. Stokes:
  sum_c q[(r,c)] = W_x(r) - W_x(r+1), so a vertically split vortex pair
  offsets the rows between the partners by +-1; the median label ignores
  any set of < L/2 offset rows.
- Margin m(theta) = min over links of (pi - |d_link|): distance of the
  nearest link to the wrapping boundary.

## Theory (proved in sector_tail.tex)

1. **Rotation bound (sharp).** The circle map theta' = arg(e^{i theta} + Z),
   |Z| = R < 1, rotates a site by at most arcsin(R). Certified by the
   production parameterization: R_max = 0.24 (rho_k = 0.24/(2|N_k|) tanh a,
   summed over NN1 and NN4 with all neighbors aligned), so
   delta_max_cert = arcsin(0.24) = 0.242366 rad. Realized by the trained
   L=128 checkpoint: R_max_real = 2.0314e-3 -> delta_max_real = 2.0314e-3
   rad (~120x below certification). Per-volume table in
   `sector_analysis/out/ckpt_bounds.json`.

2. **Sector preservation.** One masked substep moves exactly one endpoint
   of every link (checkerboard + odd-parity shells). If every link margin
   exceeds delta_max, the interpolated substep never crosses +-pi, so every
   q_p and every W_C is preserved (integer-valued continuous functions are
   constant along the interpolation). Composition: an even/odd pair needs
   margin 2 delta_max; the production layer (2 passes x 2 sublattices)
   needs sum of the 4 substep bounds <= 4 delta_max: certified 0.9695 rad,
   realized (worst layer, L=128 ckpt) 6.865e-3 rad.

3. **Crossing set.** Preservation can fail only on
   X_l subset B(m_l) = {m(theta) <= m_l}; mu(B) <= 2V * P(link within m_l)
   ~ 4 V m_l p_d(pi). Single-link von Mises estimate at beta=1.12:
   p_d(pi) = e^{-beta}/(2 pi I_0(beta)) = 0.0388/rad; measured per-link
   tails in `sector_results.json` (path endpoints, Wolff equilibrium at
   1.12 and 1.02). At L=128 the realized layer margin has ~O(10) in-margin
   links per configuration, so the sufficient condition fails for most
   configurations and the actual crossing rate is a measured quantity
   (instrumented runs). Each crossing is a local dipole event (adjacent
   plaquettes change by -+1/+-1; single row/column winding shifts by +-1);
   a median-label winding change needs >= L/2 crossings in one layer
   (Markov-bounded, zero observed).

4. **Weight decomposition (exact).** For any discrete endpoint sector
   label s: E[w | s=sigma]/E[w] = P_tar(sigma)/P_path(sigma) =: e^Lambda.
   Between-sector variance: var(w)/E[w]^2 >= chi2_sec =
   sum_sigma P_tar^2/P_path - 1; population ESS/N <= 1/(1+chi2_sec).
   Mixture semantics: sector mismatch shifts component means (rare huge
   weights at finite N, run-to-run ESS scatter) but cannot create an
   asymptotic power-law tail that no conditional component has; k-hat
   inflation from mismatch is a finite-N phenomenon. Decision rule for
   the verdict (pre-registered in the tex): topological iff extreme
   weights concentrate in mismatched sectors AND sector removal drops
   k-hat below 1/2 AND chi2_sec is an order-one fraction of the realized
   total; spin-wave otherwise.

5. **Kernel lag (physical estimate, not a theorem).** Winding relaxation
   under local kernels requires pair transport around a cycle: barrier
   ~ 2 pi beta Upsilon ln L (2 pi beta Upsilon ~ 4 at the BKT point), so
   64 annealing kernels cannot re-equilibrate winding; vortex density
   relaxes locally but lags the steep equilibrium decrease from beta=1.02
   to 1.12. Predicted sign: path over-populates wound/high-n_v sectors,
   the largest weights sit at low n_v (Lambda > 0 there).

## Data

- Stored production stream (immutable): 
  `configs_eta_equaless_20260728/L128_snf_b1.12_chunk0000..0027_*.npz`,
  28 chunks x 100352 = 2,809,856 trajectories, per-sample W + theta
  (float16) + M, E, vortex (float64). This is the manuscript's
  N=2,809,856 / ESS=1750.48 stream. Also L64 (24,064), L32 (7,168),
  `configs_eta_v2` (L96 + second L128 stream, `theta_f16` + W), and
  `configs_eta` v1 (L64/L128 SNF + NE baseline).
- Sector rescan outputs: `sector_analysis/out_scan/sector_*.npz`
  (per-sample q_abs, q_net, winding labels + medians + disagreements,
  min_margin, margin_counts on EPS_GRID, spin-wave covariates, copies of
  W/M/E/vortex; float16 quantization affects recomputed vortex counts in
  ~5% of configs by <= 6 counts -- stored float32-derived `vortex` is
  used for n_v analysis; winding labels are quantization-exact (closed
  loops)).
- Wolff equilibrium references (fresh, this analysis):
  `sector_analysis/out_wolff/wolff_L{32,64,128}_b{1.12,1.02}_c*.npz`,
  2 cluster + 1 local sweep per measurement round.
- Instrumented transport trajectories (fresh, production checkpoints):
  `sector_analysis/out_instr/instr_L{64,128}_c*.npz`; per-substep
  crossing/flip/margin/rotation instrumentation; substep replication vs
  layer.forward checked bitwise on the first batch.

## Measured results

Auto-collected in `sector_analysis/out/sector_results.json` and
`sector_analysis/out/sector_numbers.tex`; the writeup quotes them through
macros. Summary to be finalized when all chunks are scanned:

- TODO(final): k-hat validation (expected ~0.688 standard / ~1.50 fixed-20%
  on the 28-chunk stream), ESS_abs (expected 1750.48).
- TODO(final): W-vs-sector dependence (Spearman W~n_v with chunk jackknife,
  Mann-Whitney winding split, conditional decile means).
- TODO(final): Lambda_sigma vs log(P_tar/P_path) identity check.
- TODO(final): top-10/100 localization (winding counts, n_v percentiles,
  E percentiles, transport-crossing overlap).
- TODO(final): sector lag (n_v excess in sd units; winding occupancy path
  vs Wolff at 1.12 vs 1.02).
- TODO(final): crossing rates (det mean/frac, det vs stoch flips, det
  winding changes = expected 0), realized max |dtheta| vs bound.
- TODO(final): k-hat with sectors removed; chi2_sec (winding, n_v deciles)
  vs realized chi2_tot; verdict sentence.

## Reproduction / resumption

```powershell
cd D:\thermohmcsnf2d\xy_snf\sector_analysis
python make_scan_list.py
# forward scanner (numpy) and reverse scanner (torch-CPU) may run together:
python scan_stored.py      --list scan_list.txt --out_dir out_scan
python scan_stored_fast.py --list scan_list.txt --out_dir out_scan --reverse
python ckpt_bounds.py
powershell -File run_gpu_queue.ps1     # Wolff refs + instrumented runs
python analyze_sectors.py              # aggregates, figures, macros
Copy-Item out\sector_numbers.tex ..\theory\sector_tail_numbers.tex
cd ..\theory; pdflatex sector_tail_note; pdflatex sector_tail_note
```

Everything is chunk-resumable; re-running skips complete outputs. GPU jobs
gate on >= 6000 MiB free VRAM, run one at a time, and log peak
`torch.cuda.max_memory_allocated()` (budget: <= 2 GiB). No raw production
file is ever modified.

## Limitations

- Winding-sector occupancies at beta_BKT are ~1e-5; the Wolff reference
  resolves P(W != 0) to ~30-40% relative error at the invested statistics,
  enough for a factor-level lag statement but not for a percent-level one.
- The stored endpoint configurations are float16: margins below ~2e-3 rad
  are quantization-limited; small-margin statements use the float32
  instrumented runs.
- chi2_tot = N/ESS - 1 does not converge when k-hat > 1/2 (manuscript
  Sec. V D); the chi2_sec / chi2_tot comparison is read as an inequality
  (sector component vs realized dispersion at this N), not as a limit.
- The kernel-lag relaxation-time estimate (item 5) is standard BKT
  phenomenology, quoted as a physical estimate, not proved.
