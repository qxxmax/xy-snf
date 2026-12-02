# PRD-style figures for the XY-SNF paper

All figures are produced by `../make_prd_figures.py` (XY main text)
and `../../phi4_snf/make_prd_figures_phi4.py` (phi^4 appendix).
They use the PRD style defined in `../prd_style.py`:

- Times serif font, mathtext in Computer Modern
- single-column 86.4 mm (3.404 in), double-column 180 mm (7.083 in)
- 8 pt body text, 9 pt axis labels, 7.5 pt ticks, 7 pt legend
- Wong colorblind-friendly palette (no rainbow)
- **No titles** (info goes in caption)
- 300 DPI PNG + vector PDF

## Main-text figures (XY model)

| file | size | data source | caption short |
|---|---|---|---|
| `fig_span.pdf` | two-col | `span_smc_L{16,32,64,128,256}.json` | Full-beta observables (5 panels), SNF/SMC vs HMC reference |
| `fig_bkt_scaling.pdf` | one-and-a-half col | derived from `span_smc_L{16,32,64,128}.json` | $\chi_{\rm peak}\sim L^{1.78}$ and $T^{*}(L)$ extrapolation, giving $\eta=0.22$ and $T_{\rm BKT}=0.845$ |
| `fig_uwerr.pdf` | one-and-a-half col | `uwerr_demo_local_L32.json` | Wolff $\Gamma$-method $\tau_{\rm int}$ and $N_{\rm eff}$ per observable across $\beta$ |
| `fig_autocorr.pdf` | two-col | `autocorr_L32.json` | Per-sweep $\tau_{\rm int}$, local vs Wolff, plus end-to-end cost |
| `fig_crooks_evolution.pdf` | two-col | `crooks_overlap{,_v3,_v3_wolff}_L16.npz` | $P_F(W)/P_R(-W)$ for 3 SNF setups: shows $|F-R|$ falling from $15.7$ to $1.73$ after the rho_init=0.001 + gradient-detach fix |
| `fig_kernel_training.pdf` | one-col | `train_cluster_vs_local_L16_ns64_v3.json` | ESS training curves for local / Wolff / weak inner MC kernels at $L=16$ |
| `fig_kernel_training_scaling.pdf` | one-col | `train_cluster_vs_local_L{16,32}_ns64_v3.json` | Same with $L=32$ added, showing the $V$-scaling drop |
| `fig_scaling_L.pdf` | two-col | `eval_L{16,32,64,96,128,256}_v3.json` (+ `_ns128`) | Full $L$-scaling at $n_{\rm step}=64$ and $128$: $\mathrm{ESS}_{\rm frac}(L)$, $\mathrm{var}(W)\propto V$, and the ESS gain from $23\times$ to $1\times$ as $L$ grows |
| `fig_components_ablation.pdf` | two-col | `ablation_components_L16.json` | $2^3$ ablation (prior $\times$ SNF $\times$ resampling) for XY |

## Appendix figures (phi^4)

| file | size | data source | caption short |
|---|---|---|---|
| `figA_autocorr_phi4.pdf` | two-col | `autocorr_phi4_L16.json` | HMC vs Brower--Tamayo cluster $\tau_{\rm int}$ and end-to-end cost for phi^4 |
| `figA_sw_validation.pdf` | one-and-a-half col | `validate_sw_L16.json` | $\langle|m|\rangle$ and $\langle\phi^2\rangle$ from HMC and SW+HMC agree across $\kappa$ |
| `figA_ablation_phi4.pdf` | two-col | `ablation_phi4_v3_L16.json` | $2^3$ ablation for phi^4 with the fixed SNF; bias drops from 15.5 to 3.7$\sigma$ for SNF cells |
| `figA_work_dist_phi4.pdf` | one-col | `ablation_phi4_v3_W_L16.npz` | Forward work distributions for the four AIS cells |
| `figA_crooks_phi4.pdf` | one-and-a-half col | `crooks_overlap_phi4_v3_L16.npz` | phi^4 Crooks overlap, NE vs SNF; the wild $|F-R|$ exposes the HMC Z2 tunneling failure |
| `figA_phi4_vs_xy.pdf` | one-and-a-half col | `phi4_snf_L16_ns{16,32}.json` and `xy_snf/ablation_components_L16.json` | Side-by-side SNF ESS gain for phi^4 vs XY |

## How to compile the LaTeX skeleton

```bash
cd figures_prd/
pdflatex paper_skeleton.tex
bibtex   paper_skeleton
pdflatex paper_skeleton.tex
pdflatex paper_skeleton.tex
```

The skeleton uses `revtex4-2` with the `aps,prd,reprint` options; remove
`reprint` and use `preprint` while drafting if you want larger fonts and
single column.

## Notes on the data and the SNF fix

- The "v3" data are taken after two algorithmic fixes:
  1. Smearing parameters initialised in a non-saturated regime
     (`rho_init=1e-3` instead of $0$ or $0.01$).
  2. Gradient detach around the stochastic MC kernel inside the
     non-equilibrium layer (`NED_update` / `NEDPhi4`).
- These together brought gradient norms from $\sim 10^{45}$ down to
  $\mathcal{O}(10^{-1})$ and rescued the SNF training.
- The XY span data themselves were collected with pure NE-MCMC + SMC
  resampling (no SNF), so they were correct already and have not been
  re-run.  The Crooks comparison and the kernel-training experiment use
  the fixed SNF.
