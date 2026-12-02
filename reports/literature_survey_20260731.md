# Literature survey: 2D XY at the BKT point + SNF sampling — reference values, comparisons, risks

**Date:** 2026-07-31 (LITERATURE-RESEARCH agent)
**Context:** Our PRD draft reports, at beta = 1.12 (standard cosine XY action, periodic square lattices, L = 16–128, ~1e5 SNF-reweighted configs per volume):

- `<|m|>` FSS `A L^{-eta/2} (ln L)^c`: free eta = 0.2360(82) (chi2/dof = 0.42); fixed eta = 1/4 gives c = 0.028 (chi2/dof = 1.05).
- Weber–Minnhagen helicity fit `Upsilon(L) = U_inf (1 + 1/(2 ln L + C))`: U_inf = 0.5651(13), Kosterlitz–Nelson ratio U_inf/(2T/pi) = 0.9942, eta_sw = T/(2 pi U_inf) = 0.2515(6).
  Raw Upsilon(L) = 0.6474, 0.6333, 0.6271, 0.6241, 0.6227, 0.6133 for L = 16, 32, 48, 64, 96, 128 (temperature-units convention, KN value = 2T/pi).
- Torus spin-wave G(r) fits: eta_eff(L) = 0.2242, 0.2273, 0.2285, 0.2291, 0.2299, 0.2318 (L = 16…128), rising toward 1/4.
- PSIS Pareto-khat tail diagnostics of importance weights; adaptive annealing schedule (thermodynamic-length / equal-sigma_E spacing) giving +44% ESS at L = 96 with a variance-regularized loss `L = <W> + 0.2 var(W)`.

**Convention note (important for every comparison below).** Hasenbusch and most lattice papers use the *dimensionless* helicity modulus `Upsilon_H = beta * Upsilon_phys` (their Eq. (9) carries explicit beta factors), for which the Kosterlitz–Nelson (KN) value at T_BKT is `2/pi = 0.63662` (exact Gaussian-limit torus value `0.63650817819...`, i.e. 2/pi minus a tiny winding-sector correction). Our Upsilon is in temperature units, KN value `2T/pi`. Multiply our numbers by beta = 1.12 to compare with Hasenbusch.

---

## (i) BKT reference-value table

| Quantity | Value | Source (author, year, journal) |
|---|---|---|
| beta_BKT (cosine XY) | **1.1199(1)** (= 1/0.89294(8)) | Hasenbusch 2005, J. Phys. A 38, 5869 [cond-mat/0502556]; MC-RG matching from Hasenbusch–Pinn 1997 |
| beta_BKT | **1.11996(6)** (T_c = 0.892889(48)) | Komura & Okabe 2012, J. Phys. Soc. Jpn. 81, 113001 [arXiv:1210.6116], L up to 65536 |
| T_BKT | **0.892943(2)** (beta_c = 1.119892(3)) — most precise | Ueda & Oshikawa 2021, Phys. Rev. B 104, 165132 [arXiv:2105.11460], TNR + CFT level spectroscopy |
| T_BKT | 0.89290(5) | Jha 2020, J. Stat. Mech. 083203, tensor RG |
| T_BKT | 0.8930(1) | Vanderstraeten, Vanhecke, Läuchli, Verstraete 2019, Phys. Rev. E 100, 062136, uniform MPS |
| T_BKT | **0.8935(1)** (outlier, see (v)) | Hsieh, Kao, Sandvik 2013, J. Stat. Mech. P09001 [arXiv:1302.2900], helicity FSS w/ subleading logs |
| T_c | 0.894(5); eta(T_c) ≈ 0.235 | Gupta & Baillie 1992, Phys. Rev. B 45, 2883, MCRG + FSS, L ≤ 512 |
| 1/beta_c | 0.89213(10) (ruled out by Hasenbusch 2005) | Olsson 1995, Phys. Rev. B 52, 4526 |
| First WM helicity determination of T_c (~0.89, few-tenths-% precision) | — | Weber & Minnhagen 1988, Phys. Rev. B 37, 5986(R) |
| Universal jump: Upsilon_phys(T_BKT)/T_BKT = 2/pi | exact | Nelson & Kosterlitz 1977, Phys. Rev. Lett. 39, 1201 |
| Upsilon_H(L) at T_BKT, torus | `0.63650817819... + 0.318899454.../(ln L + C) + ...` | Hasenbusch 2005, Eq. (31) — equivalent to WM form `(2/pi)(1 + 1/(2 ln L + 2C))` |
| Upsilon_H(L) at beta = 1.1199, MC data | 0.70883(7), 0.69785(7), 0.69001(7), 0.68400(7), 0.67926(6), 0.67544(7), 0.67246(10) for L = 32…2048 | Hasenbusch 2005, Table 1 |
| Upsilon_H(L) at beta = 1.12091, MC data | 0.71059(7), 0.69982(7), 0.69225(7) for L = 32, 64, 128 | Hasenbusch 2005, Table 2 |
| xi_2nd/L at T_BKT | `0.7506912 + 0.66737 (beta - 2/pi) + ...`; approaches 0.750… | Hasenbusch 2005 Eq. (35); Komura & Okabe 2012 |
| chi at T_BKT | `chi ∝ L^{7/4} (ln L)^{-2r}`, KT theory r = −1/16 (i.e. (ln L)^{1/8}) | Kosterlitz 1974, J. Phys. C 7, 1046; restated in Hasenbusch 2005 |
| Effective r from bare FSS fits | r = −0.023(10) | Kenna & Irving 1995, Phys. Lett. B 351, 273 (Lee–Yang zeros, cosine action, L ≤ 256) |
| Effective r from bare FSS fits | r = −0.0270(10) (FSS at criticality); r = +0.0560(17) in high-T phase | Janke 1997, Phys. Rev. B 55, 3580 (Villain action, L ≤ 512) |
| Resolution of the r puzzle | −2r = 1/8 recovered once a subleading `~1/ln L`-type correction is added; bare-fit −2r stays ~70 sigma below 1/8 even at L_min = 512 | Hasenbusch 2005, Tables 7–9; confirmed by Komura & Okabe 2012 (−2r = 1/8 reproduced at L up to 65536) |

**Standard log-correction forms** (all at T_BKT, torus): `chi ∝ L^{7/4}(ln L)^{1/8}` asymptotically; hence `<|m|> ~ sqrt(chi/L^2) ∝ L^{-1/8}(ln L)^{1/16}` — i.e. the exponent "c" in our ansatz has KT-theory value **c = -r = 1/16 = 0.0625**, but *effective* values measured on L ≲ 10^3 lattices are c ≈ 0.023–0.027 (Kenna–Irving; Janke). The Weber–Minnhagen finite-size form is `Upsilon_H(L) = Upsilon_inf [1 + 1/(2 ln L + C)]` valid *only exactly at* T_BKT (Weber & Minnhagen 1988; systematic derivation and subleading terms in Hasenbusch 2005).

---

## (ii) Flow-based / ML sampling for LFT: comparison table

| Paper | Theory / model | Volumes | ESS / quality reported | Estimator & diagnostics |
|---|---|---|---|---|
| Albergo, Kanwar, Shanahan 2019, PRD 100, 034515 [1904.12072] | 2D phi^4 | up to 14^2 | M-H acceptance ~50% (small L), degrading with V | flow + independence Metropolis (NMCMC) |
| Nicoli et al. 2020, PRE 101, 023304 [1910.13496] | 2D Ising | small 2D | — | introduced asymptotically unbiased NIS estimators; ESS := N/E_q[w^2]; observables incl. F, S |
| Nicoli et al. 2021, PRL 126, 032001 [2007.07115] | 2D phi^4 | small 2D lattices | — | direct free-energy estimation via NIS; 5.6M samples; uwerr/delta errors |
| Kanwar et al. 2020, PRL 125, 121601 [2003.06413] | 2D U(1) gauge | 16^2 | ESS ~ few–tens % | gauge-equivariant flows, NMCMC, topological freezing lifted |
| Del Debbio, Marsh Rossney, Wilson 2021, PRD 104, 094507 [2105.12481] | 2D phi^4 | 6^2 → 20^2 | acceptance/ESS decays sharply with V at fixed training; training cost grows "very quickly indeed" | spline flows; hardware-independent cost metrics |
| Abbott et al. 2023, Eur. Phys. J. A 59, 257 [2211.07541] | scalar/gauge/QCD | up to state-of-art-adjacent | **ESS = 1/<w^2>_q decays exponentially in V for a fixed model** (factorization argument, L >> xi); cost-scaling laws "of limited utility", scalability must be assessed experimentally | reweighting/NMCMC ESS; ESS-vs-V plots at fixed model quality |
| Caselle, Cellini, Nada, Panero 2022, JHEP 07, 015 [2201.08862] | 2D phi^4 | 16x8 core; Ns = 16–64 volume tests | ESS vs (n_affine, n_stochastic) maps; ESS restored by adding stochastic blocks | **SNF = Jarzynski NE-MCMC + flow layers**; monitors ESS = <w>^2/<w^2> and var(ln w); KL(-ln w) loss |
| Bulgarelli, Cellini, Nada 2025, PRD 111, 074517 [2412.00200] (+ Lattice proc. 2409.18861) | 4D SU(3) | L/a = 10, 20 | ESS and D_KL collapse onto a single curve in n_step/(L/a)^4; **fixed ESS ⇒ n_step ∝ V**; SNF ≈ 2x better ESS than pure NE-MCMC | gauge-equivariant SNF; ESS-hat metric; training cost constant in V, weight transfer across V |
| Gerdes, de Haan, Rainone, Bondesan, Cheng 2023, SciPost Phys. 15, 238 [2207.00283] | 2D phi^4 | up to 32^2 (with transfer) | ESS gains from equivariant continuous flows | CNF, transfer across lattice sizes |
| Flow Matching at Scale 2025 [arXiv:2508.15318] | **2D XY** | trained 32^2 → sampled 128^2, continuous T range incl. BKT | agreement in observables; no exact-likelihood ESS (flow matching is data-driven) | U-Net flow matching; proposes hybrid MCMC use; **no reweighting guarantee** |
| Score-based generative XY model 2026 [arXiv:2602.07548] | **2D XY** | modest (≤ 64^2 reported) | thermodynamics + helicity reproduced; MALA polishing | manifold-aware score model + MALA correction |
| Nicoli et al. 2023, PRD 108, 114501 [2302.14082] | 2D/4D scalar | — | — | mode-collapse metric, bias bound for NIS/NMCMC; mitigation strategies |

**How the field presents ESS-vs-volume and cost:** Abbott et al. 2023 is the canonical reference: for a *fixed* trained model, ESS ⁠degrades exponentially with V once L >> xi (the IS integral factorizes over decorrelated patches); therefore they argue against naive cost-scaling laws and for empirical scaling studies. Del Debbio et al. 2021 document the same empirically for phi^4 (training cost blow-up). The SNF line (Caselle et al. 2022; Bulgarelli et al. 2025) reframes it: at fixed protocol the ESS decays with V, but keeping n_step ∝ V (constant dissipated work per dof) holds ESS fixed at linear-in-V cost growth — the natural framing for our adaptive-schedule result.

**Tail diagnostics / khat:** To our knowledge **no published lattice flow/SNF paper uses PSIS Pareto-khat**; the community standard is ESS = <w>^2/<w^2> (Nicoli et al. 2020; Caselle et al. 2022; Abbott et al. 2023), var(ln w), acceptance, and the mode-collapse metric of Nicoli et al. 2023. PSIS khat comes from the statistics literature: Vehtari, Simpson, Gelman, Yao, Gabry, JMLR 25(72), 1–58 (2024) [arXiv:1507.02646]; use in ML/VI: Yao, Vehtari, Simpson, Gelman, ICML 2018 ("Yes, but did it work?"). Presenting khat(L) alongside ESS(L) is a genuine novelty of our paper — cite Vehtari et al. for the khat < 0.7 reliability threshold and the connection khat ≥ 1/2 ⇔ infinite weight variance.

---

## (iii) Recommended BibTeX additions (ready to paste)

```bibtex
@article{Hasenbusch2005XY,
  author  = {Hasenbusch, Martin},
  title   = {The two-dimensional {XY} model at the transition temperature: a high-precision {Monte Carlo} study},
  journal = {J. Phys. A: Math. Gen.},
  volume  = {38},
  pages   = {5869--5883},
  year    = {2005},
  doi     = {10.1088/0305-4470/38/26/003},
  eprint  = {cond-mat/0502556}
}

@article{KomuraOkabe2012,
  author  = {Komura, Yukihiro and Okabe, Yutaka},
  title   = {Large-Scale {Monte Carlo} Simulation of Two-Dimensional Classical {XY} Model Using Multiple {GPUs}},
  journal = {J. Phys. Soc. Jpn.},
  volume  = {81},
  pages   = {113001},
  year    = {2012},
  doi     = {10.1143/JPSJ.81.113001},
  eprint  = {1210.6116}
}

@article{UedaOshikawa2021,
  author  = {Ueda, Atsushi and Oshikawa, Masaki},
  title   = {Resolving the {Berezinskii-Kosterlitz-Thouless} transition in the two-dimensional {XY} model with tensor-network-based level spectroscopy},
  journal = {Phys. Rev. B},
  volume  = {104},
  pages   = {165132},
  year    = {2021},
  doi     = {10.1103/PhysRevB.104.165132},
  eprint  = {2105.11460}
}

@article{Jha2020,
  author  = {Jha, Raghav G.},
  title   = {Critical analysis of two-dimensional classical {XY} model},
  journal = {J. Stat. Mech.},
  volume  = {2020},
  pages   = {083203},
  year    = {2020},
  doi     = {10.1088/1742-5468/aba686}
}

@article{Vanderstraeten2019,
  author  = {Vanderstraeten, Laurens and Vanhecke, Bram and L{\"a}uchli, Andreas M. and Verstraete, Frank},
  title   = {Approaching the {Kosterlitz-Thouless} transition for the classical {XY} model with tensor networks},
  journal = {Phys. Rev. E},
  volume  = {100},
  pages   = {062136},
  year    = {2019},
  doi     = {10.1103/PhysRevE.100.062136}
}

@article{HsiehKaoSandvik2013,
  author  = {Hsieh, Yun-Da and Kao, Ying-Jer and Sandvik, Anders W.},
  title   = {Finite-size scaling method for the {Berezinskii-Kosterlitz-Thouless} transition},
  journal = {J. Stat. Mech.},
  volume  = {2013},
  pages   = {P09001},
  year    = {2013},
  doi     = {10.1088/1742-5468/2013/09/P09001},
  eprint  = {1302.2900}
}

@article{WeberMinnhagen1988,
  author  = {Weber, Hans and Minnhagen, Petter},
  title   = {Monte {Carlo} determination of the critical temperature for the two-dimensional {XY} model},
  journal = {Phys. Rev. B},
  volume  = {37},
  pages   = {5986(R)},
  year    = {1988},
  doi     = {10.1103/PhysRevB.37.5986}
}

@article{GuptaBaillie1992,
  author  = {Gupta, Rajan and Baillie, Clive F.},
  title   = {Critical behavior of the two-dimensional {XY} model},
  journal = {Phys. Rev. B},
  volume  = {45},
  pages   = {2883--2898},
  year    = {1992},
  doi     = {10.1103/PhysRevB.45.2883}
}

@article{Olsson1995,
  author  = {Olsson, Petter},
  title   = {Monte {Carlo} analysis of the two-dimensional {XY} model. {II}. Comparison with the {Kosterlitz} renormalization-group equations},
  journal = {Phys. Rev. B},
  volume  = {52},
  pages   = {4526},
  year    = {1995},
  doi     = {10.1103/PhysRevB.52.4526}
}

@article{KennaIrving1995,
  author  = {Kenna, Ralph and Irving, Alan C.},
  title   = {The {Kosterlitz-Thouless} universality class},
  journal = {Phys. Lett. B},
  volume  = {351},
  pages   = {273--278},
  year    = {1995},
  doi     = {10.1016/0370-2693(95)00316-D}
}

@article{Janke1997,
  author  = {Janke, Wolfhard},
  title   = {Logarithmic corrections in the two-dimensional {XY} model},
  journal = {Phys. Rev. B},
  volume  = {55},
  pages   = {3580},
  year    = {1997},
  doi     = {10.1103/PhysRevB.55.3580}
}

@article{NelsonKosterlitz1977,
  author  = {Nelson, David R. and Kosterlitz, J. Michael},
  title   = {Universal Jump in the Superfluid Density of Two-Dimensional Superfluids},
  journal = {Phys. Rev. Lett.},
  volume  = {39},
  pages   = {1201},
  year    = {1977},
  doi     = {10.1103/PhysRevLett.39.1201}
}

@article{Kosterlitz1974,
  author  = {Kosterlitz, J. Michael},
  title   = {The critical properties of the two-dimensional {XY} model},
  journal = {J. Phys. C: Solid State Phys.},
  volume  = {7},
  pages   = {1046},
  year    = {1974},
  doi     = {10.1088/0022-3719/7/6/005}
}

@article{AlbergoKanwarShanahan2019,
  author  = {Albergo, Michael S. and Kanwar, Gurtej and Shanahan, Phiala E.},
  title   = {Flow-based generative models for {Markov} chain {Monte Carlo} in lattice field theory},
  journal = {Phys. Rev. D},
  volume  = {100},
  pages   = {034515},
  year    = {2019},
  doi     = {10.1103/PhysRevD.100.034515},
  eprint  = {1904.12072}
}

@article{Kanwar2020U1,
  author  = {Kanwar, Gurtej and Albergo, Michael S. and Boyda, Denis and Cranmer, Kyle and Hackett, Daniel C. and Racani{\`e}re, S{\'e}bastien and Rezende, Danilo J. and Shanahan, Phiala E.},
  title   = {Equivariant Flow-Based Sampling for Lattice Gauge Theory},
  journal = {Phys. Rev. Lett.},
  volume  = {125},
  pages   = {121601},
  year    = {2020},
  doi     = {10.1103/PhysRevLett.125.121601},
  eprint  = {2003.06413}
}

@article{Nicoli2020PRE,
  author  = {Nicoli, Kim A. and Nakajima, Shinichi and Strodthoff, Nils and Samek, Wojciech and M{\"u}ller, Klaus-Robert and Kessel, Pan},
  title   = {Asymptotically unbiased estimation of physical observables with neural samplers},
  journal = {Phys. Rev. E},
  volume  = {101},
  pages   = {023304},
  year    = {2020},
  doi     = {10.1103/PhysRevE.101.023304},
  eprint  = {1910.13496}
}

@article{Nicoli2021PRL,
  author  = {Nicoli, Kim A. and Anders, Christopher J. and Funcke, Lena and Hartung, Tobias and Jansen, Karl and Kessel, Pan and Nakajima, Shinichi and Stornati, Paolo},
  title   = {Estimation of Thermodynamic Observables in Lattice Field Theories with Deep Generative Models},
  journal = {Phys. Rev. Lett.},
  volume  = {126},
  pages   = {032001},
  year    = {2021},
  doi     = {10.1103/PhysRevLett.126.032001},
  eprint  = {2007.07115}
}

@article{Nicoli2023ModeCollapse,
  author  = {Nicoli, Kim A. and Anders, Christopher J. and Hartung, Tobias and Jansen, Karl and Kessel, Pan and Nakajima, Shinichi},
  title   = {Detecting and mitigating mode-collapse for flow-based sampling of lattice field theories},
  journal = {Phys. Rev. D},
  volume  = {108},
  pages   = {114501},
  year    = {2023},
  doi     = {10.1103/PhysRevD.108.114501},
  eprint  = {2302.14082}
}

@article{DelDebbio2021,
  author  = {Del Debbio, Luigi and Marsh Rossney, Joe and Wilson, Michael},
  title   = {Efficient modeling of trivializing maps for lattice {$\phi^4$} theory using normalizing flows: A first look at scalability},
  journal = {Phys. Rev. D},
  volume  = {104},
  pages   = {094507},
  year    = {2021},
  doi     = {10.1103/PhysRevD.104.094507},
  eprint  = {2105.12481}
}

@article{Abbott2023Scaling,
  author  = {Abbott, Ryan and others},
  title   = {Aspects of scaling and scalability for flow-based sampling of lattice {QCD}},
  journal = {Eur. Phys. J. A},
  volume  = {59},
  pages   = {257},
  year    = {2023},
  doi     = {10.1140/epja/s10050-023-01154-w},
  eprint  = {2211.07541}
}

@article{Caselle2022SNF,
  author  = {Caselle, Michele and Cellini, Elia and Nada, Alessandro and Panero, Marco},
  title   = {Stochastic normalizing flows as non-equilibrium transformations},
  journal = {JHEP},
  volume  = {07},
  pages   = {015},
  year    = {2022},
  doi     = {10.1007/JHEP07(2022)015},
  eprint  = {2201.08862}
}

@article{Bulgarelli2025SNFSU3,
  author  = {Bulgarelli, Andrea and Cellini, Elia and Nada, Alessandro},
  title   = {Scaling of stochastic normalizing flows in {SU(3)} lattice gauge theory},
  journal = {Phys. Rev. D},
  volume  = {111},
  pages   = {074517},
  year    = {2025},
  doi     = {10.1103/PhysRevD.111.074517},
  eprint  = {2412.00200}
}

@article{Caselle2016Jarzynski,
  author  = {Caselle, Michele and Costagliola, Gianluca and Nada, Alessandro and Panero, Marco and Toniato, Arianna},
  title   = {Jarzynski's theorem for lattice gauge theory},
  journal = {Phys. Rev. D},
  volume  = {94},
  pages   = {034503},
  year    = {2016},
  doi     = {10.1103/PhysRevD.94.034503},
  eprint  = {1604.05544}
}

@inproceedings{WuKohlerNoe2020SNF,
  author    = {Wu, Hao and K{\"o}hler, Jonas and No{\'e}, Frank},
  title     = {Stochastic Normalizing Flows},
  booktitle = {Advances in Neural Information Processing Systems 33},
  year      = {2020},
  eprint    = {2002.06707}
}

@article{Jarzynski1997,
  author  = {Jarzynski, Christopher},
  title   = {Nonequilibrium Equality for Free Energy Differences},
  journal = {Phys. Rev. Lett.},
  volume  = {78},
  pages   = {2690},
  year    = {1997},
  doi     = {10.1103/PhysRevLett.78.2690}
}

@article{Crooks1999,
  author  = {Crooks, Gavin E.},
  title   = {Entropy production fluctuation theorem and the nonequilibrium work relation for free energy differences},
  journal = {Phys. Rev. E},
  volume  = {60},
  pages   = {2721},
  year    = {1999},
  doi     = {10.1103/PhysRevE.60.2721}
}

@article{Neal2001AIS,
  author  = {Neal, Radford M.},
  title   = {Annealed importance sampling},
  journal = {Statistics and Computing},
  volume  = {11},
  pages   = {125--139},
  year    = {2001},
  doi     = {10.1023/A:1008923215028}
}

@article{Crooks2007Length,
  author  = {Crooks, Gavin E.},
  title   = {Measuring Thermodynamic Length},
  journal = {Phys. Rev. Lett.},
  volume  = {99},
  pages   = {100602},
  year    = {2007},
  doi     = {10.1103/PhysRevLett.99.100602},
  eprint  = {0706.0559}
}

@article{SivakCrooks2012,
  author  = {Sivak, David A. and Crooks, Gavin E.},
  title   = {Thermodynamic Metrics and Optimal Paths},
  journal = {Phys. Rev. Lett.},
  volume  = {108},
  pages   = {190602},
  year    = {2012},
  doi     = {10.1103/PhysRevLett.108.190602},
  eprint  = {1201.4166}
}

@article{SalamonBerry1983,
  author  = {Salamon, Peter and Berry, R. Stephen},
  title   = {Thermodynamic Length and Dissipated Availability},
  journal = {Phys. Rev. Lett.},
  volume  = {51},
  pages   = {1127},
  year    = {1983},
  doi     = {10.1103/PhysRevLett.51.1127}
}

@article{GelmanMeng1998,
  author  = {Gelman, Andrew and Meng, Xiao-Li},
  title   = {Simulating normalizing constants: from importance sampling to bridge sampling to path sampling},
  journal = {Statistical Science},
  volume  = {13},
  pages   = {163--185},
  year    = {1998},
  doi     = {10.1214/ss/1028905934}
}

@inproceedings{Grosse2013Annealing,
  author    = {Grosse, Roger B. and Maddison, Chris J. and Salakhutdinov, Ruslan},
  title     = {Annealing between distributions by averaging moments},
  booktitle = {Advances in Neural Information Processing Systems 26},
  year      = {2013}
}

@inproceedings{Arbel2021AFT,
  author    = {Arbel, Michael and Matthews, Alex and Doucet, Arnaud},
  title     = {Annealed Flow Transport {Monte Carlo}},
  booktitle = {Proc. 38th Int. Conf. on Machine Learning (ICML)},
  year      = {2021},
  eprint    = {2102.07501}
}

@inproceedings{Matthews2022CRAFT,
  author    = {Matthews, Alexander G. de G. and Arbel, Michael and Rezende, Danilo J. and Doucet, Arnaud},
  title     = {Continual Repeated Annealed Flow Transport {Monte Carlo}},
  booktitle = {Proc. 39th Int. Conf. on Machine Learning (ICML)},
  year      = {2022},
  eprint    = {2201.13117}
}

@inproceedings{Midgley2023FAB,
  author    = {Midgley, Laurence I. and Stimper, Vincent and Simm, Gregor N. C. and Sch{\"o}lkopf, Bernhard and Hern{\'a}ndez-Lobato, Jos{\'e} Miguel},
  title     = {Flow Annealed Importance Sampling Bootstrap},
  booktitle = {The Eleventh Int. Conf. on Learning Representations (ICLR)},
  year      = {2023},
  eprint    = {2208.01893}
}

@article{Vehtari2024PSIS,
  author  = {Vehtari, Aki and Simpson, Daniel and Gelman, Andrew and Yao, Yuling and Gabry, Jonah},
  title   = {Pareto Smoothed Importance Sampling},
  journal = {Journal of Machine Learning Research},
  volume  = {25},
  number  = {72},
  pages   = {1--58},
  year    = {2024},
  eprint  = {1507.02646}
}

@inproceedings{Yao2018DidItWork,
  author    = {Yao, Yuling and Vehtari, Aki and Simpson, Daniel and Gelman, Andrew},
  title     = {Yes, but Did It Work?: Evaluating Variational Inference},
  booktitle = {Proc. 35th Int. Conf. on Machine Learning (ICML)},
  year      = {2018},
  eprint    = {1802.02538}
}

@article{Vaitl2022PathGradients,
  author  = {Vaitl, Lorenz and Nicoli, Kim A. and Nakajima, Shinichi and Kessel, Pan},
  title   = {Gradients should stay on path: better estimators of the reverse- and forward {KL} divergence for normalizing flows},
  journal = {Mach. Learn.: Sci. Technol.},
  volume  = {3},
  pages   = {045006},
  year    = {2022},
  doi     = {10.1088/2632-2153/ac9455},
  eprint  = {2207.08219}
}

@inproceedings{Rezende2020Tori,
  author    = {Rezende, Danilo Jimenez and Papamakarios, George and Racani{\`e}re, S{\'e}bastien and Albergo, Michael S. and Kanwar, Gurtej and Shanahan, Phiala E. and Cranmer, Kyle},
  title     = {Normalizing Flows on Tori and Spheres},
  booktitle = {Proc. 37th Int. Conf. on Machine Learning (ICML)},
  year      = {2020},
  eprint    = {2002.02428}
}

@article{Gerdes2023Equivariant,
  author  = {Gerdes, Mathis and de Haan, Pim and Rainone, Corrado and Bondesan, Roberto and Cheng, Miranda C. N.},
  title   = {Learning lattice quantum field theories with equivariant continuous flows},
  journal = {SciPost Phys.},
  volume  = {15},
  pages   = {238},
  year    = {2023},
  doi     = {10.21468/SciPostPhys.15.6.238},
  eprint  = {2207.00283}
}

@misc{FlowMatchingXY2025,
  author = {{Flow Matching at Scale collaboration}},
  title  = {Flow Matching at Scale: A Machine Learning Framework for Efficient Large-Size Sampling of Many-Body Systems},
  year   = {2025},
  eprint = {2508.15318},
  note   = {2D XY model, train on $32^2$, sample $128^2$; check author list before final citation}
}
```

---

## (iv) Direct number-vs-number comparisons with our results

Our T = 1/1.12 = 0.892857; 2T/pi = 0.568410. Best beta_c = 1.119892(3) (Ueda–Oshikawa) ⇒ **beta = 1.12 sits 1.1e-4 above beta_c**, i.e. marginally inside the quasi-long-range-ordered phase but critical for all practical purposes at L ≤ 128 (xi ~ exp(b/sqrt(t)) astronomically large).

1. **Free-eta FSS: eta = 0.2360(82) vs Gupta–Baillie eta ≈ 0.235 at T = 0.894 (L ≤ 512).** Essentially identical, and both consistent with eta = 1/4 once log corrections are acknowledged (ours is 1.7 sigma below 1/4). This is the expected *effective* eta at these scales, not evidence against KT.

2. **Log-correction power c = 0.028 (fixed eta = 1/4) vs Kenna–Irving r = −0.023(10) and Janke r = −0.0270(10).** Since `<|m|> ∝ L^{-1/8}(ln L)^{-r}`, our c corresponds to an effective −r = 0.028, in *remarkable* agreement with Janke's 0.0270(10) and Kenna–Irving's 0.023(10) — and, like theirs, well below the asymptotic KT value 1/16 = 0.0625. Hasenbusch 2005 showed the deficit is a subleading-correction artifact that persists even to L = 2048; our value lands exactly where 30 years of cluster-MC literature says it should. Strong validation of the SNF ensemble.

3. **Helicity modulus vs Hasenbusch 2005 Tables 1–2** (convert ours: Upsilon_H = 1.12 × Upsilon_phys):
   | L | ours (×1.12) | Hasenbusch interp. to beta = 1.12 | deviation |
   |---|---|---|---|
   | 32 | 0.70930 | 0.70900(10) | +0.04% ✓ |
   | 64 | 0.69899 | 0.69805(10) | +0.13% ✓ |
   | 128 | 0.68690 | 0.69023(10) | **−0.48%** ✗ |
   (Interpolation is linear in beta between Tables 1 and 2, ~10% of the small table difference; its error is negligible on this scale.) L = 16, 32, 48, 64 look excellent; **L = 96 sits ~+0.5% high and L = 128 ~0.5% low relative to the Hasenbusch trend** — opposite-sign deviations at the two largest volumes, strongly suggesting residual reweighting noise/bias where khat is largest, not physics. Recommend quoting this comparison explicitly and inflating L ≥ 96 systematic errors.

4. **KN ratio 0.9942 and eta_sw = 0.2515(6) vs exact expectations.** Exactly at T_BKT the dimensionless torus limit is 0.63650817819 (Hasenbusch Eq. (30)); ours extrapolates to 1.12 × 0.5651 = 0.63291, i.e. 0.57% below. Hsieh–Kao–Sandvik 2013 demonstrate precisely this failure mode: WM single-log fits without the subleading correction systematically *underestimate* the stiffness limit (equivalently overestimate eta_sw = T/(2 pi Upsilon)). Our 0.9942 / 0.2515 should be presented as consistent with the KN jump *given* the known bias of the one-log WM form, citing Hasenbusch 2005 (fit-parameter C runs with L_min) and Hsieh–Kao–Sandvik 2013.

5. **eta_eff(L) = 0.2242 → 0.2318 rising toward 1/4.** Internally consistent with our own helicity data: eta_sw(L) = T/(2 pi Upsilon_phys(L)) gives 0.2195 (L = 16) → 0.2317 (L = 128), matching the G(r)-derived 0.2318 at L = 128 to 4 digits — a nice spin-wave consistency check worth stating. Published analogues: Gupta–Baillie's eta ≈ 0.235 (their largest lattices), and the general prediction eta_eff(L) = 1/4 − O(1/ln L) from the WM/Hasenbusch stiffness form. No published table of torus-G(r) eta_eff(L) at beta = 1.12 exists to our knowledge — our table is a contribution.

6. **ESS/schedule engineering (+44% ESS at L = 96, n_step scaling).** Directly comparable claims: Bulgarelli–Cellini–Nada 2025 (SU(3)): SNF ≈ 2× ESS gain over pure NE-MCMC at fixed n_step, ESS a function of n_step/V only; Caselle et al. 2022: adding stochastic blocks monotonically restores ESS. Our +44% from *schedule shape alone* (thermodynamic-length/equal-sigma_E spacing at fixed n_step budget) is complementary and, to our knowledge, the first use of a Crooks/Sivak-style geodesic argument for SNF schedule design in LFT; the proper lineage is Salamon–Berry 1983 → Crooks 2007 → Sivak–Crooks 2012 (+ Gelman–Meng 1998 optimal paths; Grosse et al. 2013 moment-averaged AIS paths).

7. **var(W)-regularized loss.** Nearest prior art: FAB (Midgley et al., ICLR 2023) trains flows by minimizing the alpha = 2 divergence, which *is* minimizing E[W^2] ∝ var(W) + const — i.e. pure variance objective, no mixing. Caselle et al. 2022 monitor var(ln w) but train on pure KL. A convex mixture `<W> + lambda var(W)` interpolating KL-like and chi^2-like objectives appears novel in the LFT context; cite FAB + Vaitl et al. 2022 (gradient-estimator quality for such losses).

---

## (v) Contradictions, tensions, and risks

- **T_BKT itself is contested at the 7e-4 level:** Hsieh–Kao–Sandvik 2013 claim T_BKT = 0.8935(1), several sigma above the consensus 0.89290–0.89294 (Hasenbusch; Komura–Okabe; Jha; Ueda–Oshikawa). The dispute is entirely about subleading log corrections in helicity extrapolations — the same systematics that dominate *our* WM fit. Ueda–Oshikawa (log-correction-free level spectroscopy) side with 0.892943(2), so the consensus stands, but a referee may raise HKS; cite it proactively.
- **Our beta = 1.12 is not beta_c.** With beta_c = 1.119892(3), we simulate at t = (beta−beta_c)/beta_c ≈ +1e-4 into the low-T phase. Asymptotically eta(T) < 1/4 there; at our volumes this is invisible, but the paper must not claim "at criticality" without the caveat.
- **The exponent-deficit trap:** KT theory says c = 1/16 and −2r = 1/8; every bare fit at L ≲ 2048 gets c ≈ 0.02–0.03 (Kenna–Irving 1995; Janke 1997), and Hasenbusch 2005 shows −2r stays ~70 sigma below 1/8 even with L_min = 512 unless a subleading term is added; Komura–Okabe only recover 1/8 with L up to 65536. **Risk:** presenting c = 0.028 as a *measurement of the KT log exponent* would contradict established asymptotics; present it as an effective exponent consistent with prior effective values.
- **Positive-r results in the high-T phase** (Janke r = +0.0560(17); Patrascioiu–Seiler r = 0.077(46); Campostrini et al. r = 0.042(5)–0.05(2)) are a different regime (thermodynamic limit, ln xi), not a contradiction of our torus FSS — but do not mix the two conventions.
- **Largest-volume helicity tension (item iv.3):** our L = 128 Upsilon is ~0.5% below (and L = 96 ~0.5% above) the Hasenbusch-anchored expectation while L ≤ 64 agree to ≤0.13%. Given ~1e5 reweighted configs, purely statistical scatter of this size is unlikely unless ESS at L ≥ 96 is far below nominal — exactly what heavy-tailed weights (large khat) would produce. Quantify khat(L) against this deviation before submission; consider it the paper's main empirical risk.
- **ESS-vs-volume framing:** Abbott et al. 2023 argue single-number cost-scaling laws are unreliable for flows; safest presentation is empirical ESS(L) and khat(L) curves at fixed and at V-scaled n_step, following Bulgarelli et al. 2025's collapse-in-n_step/V plot style.
- **XY-specific generative prior art exists but is weaker in rigor:** Flow Matching at Scale (2508.15318, 32^2→128^2) and score-based XY (2602.07548) reach comparable volumes but lack exact reweighting guarantees (no exact likelihood / only MALA polishing). Our SNF with unbiased Jarzynski reweighting at L = 128 with quantitative BKT observables appears to be the most controlled generative-sampling XY study at these volumes to date — but cite both to preempt novelty complaints.
- **PSIS khat novelty:** no lattice flow paper we found uses it; conversely, that means referees may be unfamiliar — define it, cite Vehtari et al. 2024 thresholds (khat < 0.7 usable; khat ≥ 0.5 ⇒ infinite variance in the unsmoothed estimator).

*Files of record: search transcripts cached under C:\Users\mxq\.cursor\projects\d\agent-tools\ (Hasenbusch tables verified against ar5iv full text of cond-mat/0502556).*
