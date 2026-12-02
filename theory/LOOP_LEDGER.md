# Derivation loop ledger

One loop, run until every row below is CLOSED. Each round: agents work in
parallel -> results land -> this ledger is updated -> whatever is still OPEN
becomes the next round's assignment -> writing round -> repeat.

A row closes only when the proof is complete or the number is measured with an
error bar. "Plausible", "as is well known", and "expected" do not close a row.

Status: OPEN | RUNNING | CLOSED | FAILED (with reason) | DROPPED (with reason)

---

## Thesis

The real span of SU(2) in M_2(C) is the quaternions, a normed division algebra.
Hence any sum of SU(2) matrices is rho*Omega with rho >= 0 and Omega in SU(2).
Three facts fail together the moment that stops being true:

  1. the Wolff cluster update exists                  -> gone for N >= 3
  2. the one-shot heat bath is exact                  -> Cabibbo-Marinari for N >= 3
  3. the staple direction is free                     -> SVD + det-phase for N >= 3

### CORRECTED after round 1 (agent A). My original statement was wrong.

**What I wrote first, and why it is false.** I claimed "a Wolff embedding exists
iff the ambient involution has k = dim V_- = 1".  Agent A produced an explicit
FK-compatible counterexample with k_eff = 2 (a bent invariant circle), so the
"only if" direction fails in general.  The naive 4-cycle argument really did
need the four vectors to be realizable ON the manifold -- true on spheres, false
in general, exactly the gap flagged as A3.

**Correct chain.**
  1. The embedding identity and K_xy = beta <phi-_x, phi-_y> hold for ANY
     isometric ambient involution, any k.  (Prop. 1)
  2. Detailed balance holds for ANY admissible involution -- boundary
     non-activation factors cancel the Boltzmann ratio, which is also why the
     single-cluster variant needs no accept/reject.  (Prop. 2)
     **So the obstruction is not validity of the update.  It is FK structure.**
  3. Switching lemma: FK-representability <=> a global sign function on the
     target with sigma sigma' <P_- phi, P_- psi> >= 0 (Harary balance).
  4. Master criterion: k=1 => FK holds; conversely FK-compatible => the fixed
     set of R restricted to M has a **codimension-one totally geodesic
     component** across which R reflects.  The right criterion is this
     *intrinsic* reflection hypersurface, not the ambient k.  On spheres the two
     coincide and the clean "iff k=1" dichotomy is recovered.
  5. Totally geodesic => Lie triple system.  su(N>=3) has **no codimension-one
     Lie triple system** (explicit root-space computation), while every r-perp
     in su(2) is one.  Hence no reflection hypersurface, hence no FK-compatible
     embedding at any k.
  6. Independent algebraic route, cleaner than the one I proposed: no hyperplane
     reflection of M_N(C) maps SU(N>=3) even INTO U(N).  Unitarity linearizes,
     forces r-dagger r = 1/N, and collapses to a false identity.  This needs no
     preserver classification and handles general Q automatically, so my gap
     A11 is bypassed rather than closed.  The N=2 escape is exactly
     Cayley-Hamilton on H.

The conclusion {manifolds admitting Wolff} INTERSECT {SU(N) manifolds}
= {U(1), SU(2)} survives.  The route to it does not.

---

## A. The obstruction theorem                             owner: agent A -- ROUND 1 COMPLETE

Files: theory/cluster_obstruction.tex (72.5 KB, ASCII, compiles standalone:
2 passes, 12 pages, zero errors, zero unresolved refs or citations),
theory/cluster_obstruction_notes.md.  All 25 references verified.

**PRIORITY PROBLEM -- read before writing anything.**  Caracciolo, Edwards,
Pelissetto and Sokal, Nucl. Phys. B403, 475 (1993), **Appendix B already proves
the classification**: no codimension-one involutive isometries of CP^{N-1} for
N>=3, and none of SU(N>=3).  The central no-go of this workstream is therefore a
**re-derivation of a 1993 result, not a new theorem**.  Agent A credits CEPS as
the origin of the criterion throughout the appendix, which is correct and must
stay.  What remains genuinely ours: the detailed-balance proof for arbitrary k
(isolating that the obstruction is FK structure and not validity), the switching
lemma, the intrinsic reflection-hypersurface form of the criterion, the gauge
cone theorem, the subgroup-embedding analysis, the frustration certificate
(workstream D), and the tau_int cost measurement (B + D).  **F3 and F4 must be
rewritten around that, and no draft may claim priority for the no-go itself.**

Also corrected: the CP^3/CP^4 z ~ 2 numerics are **Jansen-Wiese (1992)**, not
CEPS.  CEPS measured z = 1.5(5) for idealized codimension-2 O(4).

Deliberately NOT cited because verification failed or was incomplete:
Niedermayer 1988, Rusakov 1990, Migdal 1975, Kandel-Domany.

### Errors agent A found in my sketch, all now corrected in the tex

| # | my claim | reality |
|---|----------|---------|
| 1 | FK exists iff k=1 | false in general; explicit k_eff=2 counterexample. Correct criterion is the intrinsic codim-one reflection hypersurface. |
| 2 | span_R SU(N) = M_N(C) for N>=2 | false at N=2, the span is H; the naive R^8 count gives k=4=1+3 |
| 3 | p = 1 - exp(-2 beta |a_x||a_y|) | needs the alignment constraint delta |
| 4 | gauge plaquette weight admits no nonnegative decomposition | true only for UNSIGNED constraints. With **signed** pair constraints an explicit nonnegative decomposition DOES exist (a duality shadow). Stated openly so a referee cannot spring it. |
| 5 | Q is a general real 4x4 matrix; Q ~ 1 <=> M ~ unitary | both false. Q is the 4-parameter conformal family 2 L_{P_H(M)}; the iH part of M decouples identically. Correct statement: P_H(M) in R*1 <=> bond proportional to the PCM form. |

### Original rows

**A1-A18 are all CLOSED**, as amended by the corrections above. Notes on the
ones that did not close the way they were written: A3 needed the realizability
hypothesis and the conclusion changed; A4 resolved as "no site-local absorption"
upgraded to the intrinsic geometric statement; A8, my weakest link, was closed
not by a constant-curvature theorem but by the sharper route totally geodesic =>
Lie triple system => explicit root-space computation in su(N>=3); A11 was
bypassed entirely by the U(N) argument rather than closed; A13 holds only for
unsigned constraints; A14 was restated.

| id | statement | status |
|----|-----------|--------|
| A1 | Embedding identity: <phi_x(e_x),phi_y(e_y)> = <phi+,phi+> + e_x e_y <phi-,phi-> for any k | RUNNING |
| A2 | k=1 => site-local sign absorption exists => FK applies; bond prob p=1-exp(-2 beta |a_x||a_y|) | RUNNING |
| A3 | k>=2 => no site-local sign absorption. 4-cycle argument. **Gap: the four configs must be simultaneously realizable ON the manifold, not merely in V-. State the hypothesis and prove it for the manifolds used.** | RUNNING |
| A4 | Is the conclusion "no site-local absorption" or the stronger "no FK representation at all"? Be precise about which is proved. | RUNNING |
| A5 | Re Tr(U_x^dag U_y) = 2 u_x . u_y, so SU(2) PCM = O(4) sigma model exactly | RUNNING |
| A6 | The SU(2) reflection U -> -R U^dag R: in SU(2), involutive, isometric, k=1 | RUNNING |
| A7 | Full detailed-balance proof for single-cluster SU(2) Wolff, incl. why no accept/reject step | RUNNING |
| A8 | Geometric obstruction: reflection hypersurfaces in all directions => constant curvature. **Needs the correct classical theorem with a real citation, not hand-waving. This is the weakest link.** | RUNNING |
| A9 | su(2) has no 2-dim abelian subalgebra, so A8 correctly does not exclude SU(2) | RUNNING |
| A10 | Algebraic census: C-linear preservers have even k, never 1 | RUNNING |
| A11 | Conjugate-linear preservers: involution forces U -> mu Q U^dag Q. **Gap: only Q=1 was done; close general Q, either by conjugation or by computing tr R = 2N^2 - 2k directly.** | RUNNING |
| A12 | Real span of SU(N) is M_N(C) for N>=3 but is H (real dim 4) for N=2 -- why k=1 is possible only there | RUNNING |
| A13 | Plaquette obstruction: cosh K + sinh K e1e2e3e4 admits no FK decomposition into nonneg weights over partition constraints. Characterize the cone and show the 4-spin term is outside. | RUNNING |
| A14 | Subgroup embedding does not rescue SU(3): R^T Q R = Q fails unless Q ~ 1, equivalently unless M is proportional to a unitary | RUNNING |
| A15 | Contrast: Re Tr(gM) IS linear in g, which is why Cabibbo-Marinari heat bath works where the cluster move does not | RUNNING |
| A16 | 2D pure gauge is not a testbed (axial gauge decouples plaquettes); the sigma models are, and they share asymptotic freedom with 4D YM, which XY does not | RUNNING |
| A17 | Literature: verify Caracciolo-Edwards-Pelissetto-Sokal on embedding failure for CP(N-1); Chandrasekharan-Wiese meron cluster / D-theory as an escape that changes the configuration space | RUNNING |
| A18 | Ladder: XY=O(2), O(3), SU(2)=O(4) admit Wolff; SU(N>=3) PCM, CP(N-1) N>=3, gauge theories do not | RUNNING |
| A19 | Hurwitz connection: R, C, H, O are the only normed division algebras; S^1, S^3 the only sphere groups. Is this a corollary or an independent route? **Now partly answered: agent A's N=2 escape is exactly Cayley-Hamilton on H, so the division-algebra fact is the mechanism, not a separate proof. Decide in round 2 whether to present it as intuition or drop it.** | OPEN |

### Gaps agent A declared open

| id | statement | status |
|----|-----------|--------|
| A20 | The no-go covers embedding/FK schemes **on the given configuration space**. Meron-cluster and D-theory change the space and are cited, not excluded -- they cannot be. | CLOSED as a scope statement |
| A21 | The CP^{N-1} ladder entry cites CEPS's classification rather than re-proving it | OPEN (acceptable; decide in round 2 whether to re-prove) |
| A22 | Ergodicity argued at physics rigor, not proved | OPEN |

## B. SU(2) numerics                                             owner: agent B

| id | statement | status |
|----|-----------|--------|
| B1 | Re Tr = 2 u.u to machine precision | RUNNING |
| B2 | Quaternion/matrix round trip; U^dag U = 1, det U = 1 to 1e-12 | RUNNING |
| B3 | Reflection is an involution, an isometry, and maps SU(2)->SU(2) | RUNNING |
| B4 | Global reflection preserves the action exactly (sharp, non-statistical test of bond logic) | RUNNING |
| B5 | Wolff vs local Metropolis agree on E and chi, pulls in sigma, on a tiny lattice | RUNNING |
| B6 | Strong-coupling limit of E derived and verified | RUNNING |
| B7 | Weak-coupling / spin-wave leading term verified | RUNNING |
| B8 | E and xi_2nd vs published values, pulls in sigma. **If no trustworthy reference exists, say so; do not invent one.** | RUNNING |
| B9 | tau_int(chi) vs xi_2nd for Wolff and for local; extract or bound z | RUNNING |
| B10 | Peak VRAM <= 4 GB measured, not estimated | RUNNING |
| B11 | **Bug reported by agent C**: `su2/pcm.py::peak_host_ram_mib()` returns 0 on this machine. Agent C worked around it locally with a K32GetProcessMemoryInfo fallback rather than editing pcm.py. Fix at the source in round 2. | OPEN |
| B12 | Agent C needed quaternion multiplication, which pcm.py lacks; it lives in a marked block in `su2/transport_su2.py` with convention m(a)m(b)=m(b*a), unit tested. Merge into pcm.py in round 2. | OPEN |

## C. SU(2) transport                                     owner: agent C -- ROUND 1 COMPLETE

Files: theory/transport_su2.tex, su2/transport_su2.py, su2/tests_transport_su2.py

| id | statement | status |
|----|-----------|--------|
| C1 | Existing O(2) transport is a **checkerboard coupling layer**, not a global shift and not literal stout: theta' = arg(e^{i theta} + Z), Z from the frozen sublattice, |Z|<1 for invertibility (rho_max=0.24), diagonal Jacobian (1+R cos D)/|w|^2, closed-form inverse via a quadratic | CLOSED |
| C2 | Sigma = rho Omega for SU(2), rho = sqrt(det Sigma). SU(3) counterexample 1+diag(1,w,wbar) given | CLOSED |
| C3 | SU(2)_L x SU(2)_R -> SO(4) surjective with kernel Z_2 = {(1,1),(-1,-1)}; full group is O(4) = SO(4) x| Z_2^kappa with kappa: U -> U^dag | CLOSED |
| C4 | Geodesic map equivariant and analytically invertible | CLOSED |
| C5 | J = g'(theta) (sin g/sin theta)^{d-1}, d=3, derived in an orthonormal geodesic-polar frame | CLOSED |
| C6 | d=1 reduction reproduces the manuscript formula **bitwise (difference exactly 0.0)** for the stout profile | CLOSED |
| C7 | Even/odd by coordinate parity makes the tangent Jacobian exactly block diagonal, diag(g',r,r) per site; simultaneous update produces d omega_x / d u_y off-diagonal blocks with no closed form | CLOSED |
| C8 | RQS spline monotone by construction (implemented); Fourier bound sum k|c_k| <= 1-delta derived **and proved sharp** | CLOSED |
| C9 | theta->0,pi give J -> g'(0)^3, g'(pi)^3; endpoint conditions are necessary for continuity; rho=0 is a measure-zero analytic subset, handled by a smooth gate h(rho)=rho^2/(rho^2+rho_0^2) degenerating to the identity | CLOSED |
| C10 | Analytic logdet vs autograd in intrinsic coords: **<= 1.1e-14**, cross-site off-diagonal blocks exactly 0, slogdet sign positive (orientation preserving) | CLOSED |
| C11 | var(W)|_{S^3} ~ 3 var(W)|_{S^1} at matched per-dof accuracy => collapse volume V* shrinks 3x, L* by sqrt(3). Assumption "matched epsilon-bar" flagged as conjecture. | CLOSED |
| C12 | **Completeness proposition (stronger than asked)**: any SO(4)-equivariant single-site staple map must be radial, with coefficients depending only on the invariants (rho, cos theta). So the radial form is not a choice, it is forced. In d=1 the stabilizer is trivial and J commutes with SO(2), which is exactly why the XY case needs reflection equivariance imposed separately -- explains a step in the manuscript that previously looked ad hoc. | CLOSED |
| C13 | **Error found in my proposed form**: exp[alpha P log(U^dag Omega)] U is NOT on the geodesic unless U and Omega commute. Correct left-translated form uses log(U Omega^dag). Agent E's assigned form U' = Omega exp(h(log(Omega^dag U))) is the correct one and is unaffected. | CLOSED |
| C14 | Two real numerical bugs found and fixed: ill-conditioned spline inverse (6.4e-12 -> 2.3e-15 via bin-width floor plus one Newton polish); 0/0 noise at theta ~ pi-1e-8 (1.5e-7 -> 1e-14 via a limit-form switch at sin theta ~ eps^{1/3}) | CLOSED |

Open items carried to round 2:
- C-r2a: C^1 continuation of the rho-gate across s=0 has only a scaling argument, not a proof
- C-r2b: logdet round-trip only ~1e-10 exactly at the pole-switch shell; no dedicated test
- C-r2c: multi-shell staple, multi-pass smearing, end-to-end integration with flow.Flow not run
- C-r2d: no training was done; every post-training claim in C11 is conjecture

## D. SU(3) numerics and the obstruction certificate             owner: agent D

| id | statement | status |
|----|-----------|--------|
| D1 | Haar sampling with the phase ambiguity fixed, and tested | RUNNING |
| D2 | project_su3 idempotent; U^dag U = 1, det = 1 to 1e-12 | RUNNING |
| D3 | Cabibbo-Marinari block reduction derived explicitly, not assumed | RUNNING |
| D4 | Heat bath leaves the Boltzmann weight invariant (histogram vs exact one-site weight) | RUNNING |
| D5 | Eigenspace census: observed k values for N=2,3(,4). Expect k=1 only for N=2. **A k=1 map at N=3 would refute A -- report loudly.** | RUNNING |
| D6 | Frustrated plaquette fraction, SU(2) true reflection: must be EXACTLY zero (positive control) | RUNNING |
| D7 | Frustrated fraction, SU(2) with a wrong k=2,3 involution: nonzero | RUNNING |
| D8 | Frustrated fraction, SU(3) best candidates and subgroup embedding, vs beta, with error bars. **Do not round 1e-4 to zero.** | RUNNING |
| D9 | ||Q - (trQ/4) 1||_F / ||Q||_F : how badly the sphere structure fails | RUNNING |
| D10 | tau_int vs xi for CM heat bath; z with uncertainty. Expect ~2 against SU(2) Wolff ~0. | RUNNING |
| D11 | E, xi_2nd vs published SU(3) PCM values, pulls in sigma | RUNNING |
| D12 | Strong- and weak-coupling limits derived and verified | RUNNING |

## E. General compact group transport                     owner: agent E -- ROUND 1 COMPLETE

Files: theory/transport_sun.tex, theory/transport_sun_refs.bib, su3/transport_su3.py,
su3/tests_transport_su3.py.  31/31 checks pass.  Peak RAM 263 MB, VRAM 0 (CPU-only torch).

| id | statement | status |
|----|-----------|--------|
| E1 | Omega is the unitary polar factor with the det phase removed | CLOSED |
| E2 | **Exact det-phase solution, and the naive branch really is wrong.** Stationarity d_i sin phi_i = lambda; at most one obtuse angle, necessarily on the smallest singular value. With sigma=|delta| and s_c = sum_i arcsin(d_min/d_i): branch A (sigma <= s_c) all acute; branch B (sigma > s_c) flips the smallest, second-order condition coincides with the descending branch of G. det^{1/N} is exact only for delta=0 or all singular values equal; loss at small delta = (delta^2/2)[sum d/N^2 - (sum 1/d)^{-1}] >= 0. Worked case d=(2,1.5,0.05), delta=0.98pi: obtuse branch beats naive by **1.61**. Degenerates to the complex continuum of the real Kabsch/Umeyama flip. | CLOSED |
| E3 | det Sigma = 0 and delta=pi ties are measure zero with a deterministic tie-break; **repeated singular values are not an obstruction** (phases equal on the degenerate block, SVD frame ambiguity cancels) | CLOSED |
| E4 | Equivariance survives the phase step: 7.1e-15; agrees with exhaustive torus search to 1.3e-14 over 4000 random SU(3) | CLOSED |
| E5 | det d(exp) formula derived (paired phases cancel, exponent exactly 2, Cartan contributes 1) and checked against a brute-force matrix series to 7.6e-15 | CLOSED |
| E6 | logJ = log phi' + (d-1)log(phi/r) + sum_{j<k} 2[l(c w_jk/2) - l(w_jk/2)], l(x)=log(sin x/x). Spectral conditioning does not change the determinant (polar block-triangular structure). | CLOSED |
| E7 | SU(2) reduction: theta_geo = r/sqrt2 since SU(2) in the -Tr metric is a sphere of radius sqrt2. Collapses to C5, numerically **4.4e-15**. | CLOSED |
| E8 | U(1) reduction to log g'; matches the source Jacobian (1+R cos D)/(1+2R cos D+R^2) to **4.4e-16** | CLOSED |
| E9 | **r_inj = pi sqrt2 for all SU(N>=2)**, established as injectivity radius via Crittenden. SU(3) cut locus explicit: eigenvalues {-e^{is},-e^{is},e^{-2is}}, |s|<=pi/3, dimension 5 (codim 3); s=0 is the CP^2 conjugacy class of diag(-1,-1,1), s=+-pi/3 the two center elements. | CLOSED |
| E10 | Fundamental-domain boundary th_1-th_3=2pi is where log goes multivalued; Weyl walls are harmless via sinc series | CLOSED |
| E11 | **Yes, SNF tolerates it.** Exactness needs only bijectivity plus an a.e. C^1 Jacobian entering W; the change of variables holds pointwise. C^1 matching enforced by phi'(r_max)=1 and phi'(0)=1. Cost is expressivity on a set of Haar measure **0.11%** (fraction beyond r_max=0.99 pi sqrt2; 0.07% beyond pi sqrt2) -- unlike SU(2), this set has positive measure. | CLOSED |
| E12 | Stable sinc-series evaluation at coinciding theta_j; degenerate-spectrum round trip 2.0e-15 | CLOSED |
| E13 | Invariance of the conditioning variables proved | CLOSED |
| E14 | Analytic logdet vs autograd in intrinsic left-translated coords: **SU(2) 3.6e-14, SU(3) 5.0e-14**; second-difference cross-check on full Haar configs incl. branch-switching sites 5.2e-9 | CLOSED |
| E15 | var(W) = 2 KL + O(kappa_3); Gaussian/spin-wave KL additive over Lie-algebra modes => var(W) ~ V d eps^2, so **S^1 : S^3 : SU(3) = 1 : 3 : 8** in the exponent, i.e. n_step ~ d V. The group-independence of eps-bar is flagged as conjecture; 8x is a lower bound since eps-bar may itself grow with d at fixed parameter budget. | CLOSED |
| E16 | **Independent confirmation of C11.** Agent C derived var(W)|_{S^3} ~ 3 var(W)|_{S^1} from a different starting point (matched per-dof accuracy on the sphere); agent E gets the same factor 3 as the d=1 vs d=3 case of a general linear-in-d law. Two routes, same number, agents did not coordinate. | CLOSED |
| E17 | **Novelty honestly downgraded.** The staple trace-maximization projection is classic lattice QCD; the stationarity equations already appear in the quantum-control literature (Birtea-Casu-Comanescu 2022), so E2 is best presented as an explicit global/equivariant form of a known result, with rediscovery risk declared in the tex. Only the *combination* is claimed. | CLOSED |

Open items carried to round 2:
- E-r2a: the diagonal-reduction lemma assumes distinct nonzero singular values; uniqueness on degenerate strata is not claimed
- E-r2b: minimality of the minimal-norm branch shift verified by enumeration for N=2,3 only; no general-N proof
- E-r2c: var ~ V assumes exponential clustering, fails near criticality -- and the XY paper's regime IS near-critical, so this caveat is load-bearing, not cosmetic
- E-r2d: no SU(3) flow was trained; everything is map/inverse/Jacobian correctness, not performance
- E-r2e: su3/pcm3.py did not exist when E ran, so E carries minimal helpers with a documented merge point (note: logJ enters generalized work with coefficient 1, no factor 2 from a complex-coordinate convention). Agent D is creating pcm3.py -- merge in round 2.

## F. Synthesis and writing                                      owner: this loop

| id | statement | status |
|----|-----------|--------|
| F1 | Headline figure: tau_int vs xi for SU(2)-Wolff, SU(2)-local, SU(3)-heatbath on one axis | OPEN |
| F2 | Headline table: the three-way failure (cluster / heat bath / staple) at N=2 vs N>=3 | OPEN |
| F3 | Three intro sentences written and folded in, between the BKT-difficulty paragraph and the nonequilibrium-annealing paragraph. Impossibility stated **entirely as a CEPS 1993 citation, no priority claim anywhere in the manuscript**. | CLOSED |
| F4 | **DECIDED by the user: fold into the XY manuscript.** Two or three sentences in the introduction plus a compact appendix, everything attributed to CEPS. Rationale: citing established literature is stronger than claiming a theorem, and it does not delay the PRD submission. Consequences: (i) F5a dissolves, the four cross-document references resolve for free once the material sits inside main.tex; (ii) the standalone companion is shelved, not cancelled -- revisit if B and D produce a strong frustration certificate and z gap; (iii) **the 23 pages of appendix cannot all go in**, they would double a 22-page paper, so the manuscript gets a condensed version and the full derivations stay as an archive note. | CLOSED |
| F8 | Condensed to Appendix H "Scope of Wolff-type embedded-cluster algorithms", ~2 columns over pp. 22-23 (budget was 3). Manuscript 22 -> 24 pages. Three clean passes, exit 0, zero errors, zero undefined refs or citations, **zero overfull boxes**, zero warnings. Backup main_prefold_backup.tex SHA256-verified. Full derivations copied to `archive_note\` and referenced from the appendix and the data-availability statement. | CLOSED |
| F9 | Bibliography merged, 26 -> 37 entries, all 11 new ones actually cited. Collision check run against all three sources: Wolff1989 shared with agent A, and Jarzynski1997 / WuKohlerNoe2020SNF / Caselle2022NE / BulgarelliCelliniNada2025 / Kanwar2020Equivariant shared with agent E's bib, all same key same work (E deliberately matched spelling). No duplicate keys, no key with two meanings. | CLOSED |
| F10 | **Two `[pending]` placeholders sit in Appendix H**, visible in the PDF and marked in the source: (i) the frustration-rate certificate, (ii) the dynamic-exponent gap between SU(2) Wolff and SU(3) heat bath. No numbers were invented. **Blocked on agents B and D; the manuscript cannot be submitted with these in place.** | OPEN -- blocking |
| F11 | The five cross-references all resolve correctly inside main.tex: eq:angular-transport -> Eq. (6), eq:jacobian -> Eq. (7), eq:kernel-heat -> Eq. (10), eq:snf-work -> Eq. (12), app:map-proof -> Appendix B. **Correction to my row F5b: app:map-proof was never a missing label.** It is defined at main.tex line 829; it was undefined only when transport_su2.tex was compiled standalone. My ledger called it "a genuine missing label" and that was wrong. | CLOSED |
| F12 | `CHECKSUMS_SHA256.txt` in the portable package has disagreed with main.tex since the 8/12 edits, i.e. **before** the folding round. Left untouched deliberately so as not to disturb packaging provenance. Must be regenerated before any archive is published. | OPEN |
| F13 | All G-section findings are now written in, with figure `fig_varw_scaling_20260813.pdf`, table `table_varw_scaling_20260813.tex`, and the analysis scripts copied into the package `scripts/`. | CLOSED |
| F14 | **New anomaly, single point: L=96 SNF chi pulls -2.3 sigma against the new chain-aware reference**, one of about 15 comparisons. Not written into the manuscript. Belongs to the reference-rebuild workstream to cross-check -- at 1 in 15 it is within expectation for a look-elsewhere effect, but it must not be left unexamined given the history of the L=128 chi anomaly. | OPEN |
| F15 | **Slow drift in the equal-ESS stream**: batch-mean W first half vs second half gives z = +10.5 on the 2.8M stream, from the prior pool equilibrating slowly along the stream. Cross-stream var(W) scatter is only +-0.8% and the effect on the exponents is < 0.005, so it is negligible for present conclusions, but it is recorded and should not be rediscovered later as a surprise. | OPEN -- documented, low priority |
| F16 | The provenance of the audit's original "1.404 +- 0.032 (5-point)" and "3.387 +- 0.169" could not be reproduced to the stated decimals -- likely a slightly different ensemble combination (single stream rather than merged). Statistically consistent with the refit, and the refit supersedes it. The refit is what the manuscript now quotes. | CLOSED as superseded |
| F17 | `PACKAGE_MANIFEST.csv` and `CHECKSUMS_SHA256.txt` now stale against main.tex and the new figure/table/scripts. Two other agents will also change the package. **Repackage once at the end, not incrementally.** Coordination note written to `VARW_KHAT_RESOLUTION_20260813.md`. | OPEN -- do last |
| F10 | Prefix all labels from the three appendix files to avoid collisions with main.tex | OPEN |
| F5 | Compile theory/su2_note.tex clean: no undefined refs, no undefined citations, no overfull boxes | RUNNING -- first build succeeded, 13 pages, exit 0. Four concrete defects found, below. |
| F5a | **Cross-document references**: `eq:jacobian`, `eq:angular-transport`, `eq:kernel-heat`, `eq:snf-work` point into the main XY manuscript and resolve to nothing standalone. Decide per F4: if companion paper, restate them locally; if appendix, they resolve for free. | OPEN |
| F5b | `app:map-proof` is referenced but never defined inside transport_su2.tex -- a genuine missing label, not a cross-document artifact | OPEN |
| F5c | Overfulls: 32 -> 2 by agent K's onecolumn archive-note build; the last 2 (eq:su2t-stoutJ, eq:gc-fscurv) fixed by the coordinator with split environments in the source files (agents C and H are finished, so ownership passed). Rebuild verdict: **ALL-ZERO** (0 errors, 0 undefined refs, 0 undefined cites, 0 overfulls; one benign bibtex warning, Caselle2022NE missing JHEP number field). | CLOSED |
| F5d | Bibliography not resolved: agent C appended a \bibitem block inside its tex, agent E wrote `transport_sun_refs.bib`. Merge into one `su2_note.bib`, drop the inline block, run bibtex. Mechanical, do it in the writing round. | OPEN |
| F6 | Every citation verified to exist. Anything unverified is marked as such in the text. | OPEN |
| F7 | Every unproved step listed explicitly in a "what is not proved" paragraph | OPEN |

---

## G. Improving the XY paper's large-volume story          owner: audit agent + this loop

Triggered by agent E's caveat E-r2c (var ~ V assumes exponential clustering,
fails near criticality) meeting the fact that `matrix_o2.py --n_step` defaults to
64 and was **never scaled with L**, across a factor-64 range in volume.
`staging_next_experiments/nstep_scaling_l128.py` was written 2026-07-31 to test
exactly this and never ran.

| id | finding | status |
|----|---------|--------|
| G1 | n_step = 64 for **every** production cell, confirmed from eval/train JSON, checkpoint metadata, and table_stepcount.tex independently | CLOSED |
| G2 | **var(W) is super-extensive at criticality. REFIT from raw work arrays, superseding the audit numbers.** beta=1.12, 6-point OLS over V in [256, 16384]: **alpha_NE = 1.183(6), alpha_SNF = 1.38(2)**. Delete-one-volume jackknife 0.008 / 0.015; **excluding L=128 gives 1.187(8) / 1.39(2)**, so neither fit leans on the volume whose estimator is unreliable -- and var(W) is a bounded-variable statistic, so the L=128 weight pathology does not contaminate it (three independent streams agree to +-0.8%). Off-critical control holds: beta=1.25 constant within scatter, and an independent beta 0.85->1.25 series constant to +-13% over a factor 256 in V and +-10% under n_step 64->256, verifying both factors separately. Degeneracy tested: V(c0 + c1 ln V) is worse by 4x (NE) and 9x (SNF) in chi^2 at equal parameter count, pure extensivity excluded by delta chi^2 > 18000. **These are effective exponents** -- adjacent-pair slopes drift (NE 1.15-1.24, SNF 1.23-1.50), so the asymptotic form is not fixed by this range, and the manuscript says so. | CLOSED -- new result, now in the manuscript |
| G3 | **The exponent difference is real and I understated its significance.** The paired fit of ln(var_NE / var_SNF) against ln V, which cancels volume-common systematics, gives **alpha_SNF - alpha_NE = 0.200(16)**, delete-one-volume jackknife **+-0.026**, and 0.206(22) excluding L=128 -- at least **7.7 sigma** under the most conservative treatment. Naive subtraction of the two marginal errors gives 6.7 sigma, so it *understates* rather than inflates. The variance ratio falls monotonically over six points, 3.885(24) at L=16 to 1.811(7) at L=128. **Honest counterweight**: the final adjacent pair (96->128) shows a local difference of only 0.05(3), so whether the gap persists asymptotically is undecided by this range. | CLOSED |
| G4 | **Resolved, and the answer is the good one.** (i) *k-hat verdict*: the two conventions differ only in tail length; the standard PSIS rule min(0.2N, 3 sqrt N) is correct and the fixed-20% value is **not a tail index** -- it anchors the threshold at the 80th percentile and fits bulk curvature. Proof by three independent arguments: the fixed-fraction scan rises monotonically 1%->0.772, 5%->1.003, 10%->1.184, 20%->1.501 (textbook bulk contamination); the two agree where the tail is resolved (0.147 vs 0.134 at L=48); and a true k=1.5 would force absolute ESS to stop growing, whereas it grows 414 -> 1750 as N^{0.4-0.6}, matching k~0.7-0.8. **The conventions must not be averaged.** (ii) *What is reportable*: nothing single. k-hat spans 0.688-0.876 across three independent same-checkpoint productions, ESS/N decays as N^{1-2k} with no limit, and equal-size runs scatter by an order of magnitude (0.0004 / 0.0026 / 0.0041). The manuscript now reports the run-to-run range, the k-hat interval, and the decay law. (iii) **The physics observables are NOT compromised.** Reweighted E/V, |m|, chi agree with chain-aware references (1024 chains, delete-one-chain jackknife) to <= 1.1 sigma, and to <= 0.5 sigma on the 2.8M stream; jackknife errors validated against the scatter of 28 generation-order segments; errors shrink as N^{k-1} ~ N^{-0.2} rather than N^{-1/2}. The failure is confined to the weight-moment channel. This was the single most consequential open question and it is settled by measurement, not argument. | CLOSED |
| G4b | **The matched NE-MCMC baseline is far worse behaved than the SNF.** k-hat = 0.706 at L=64 and **> 1 at L=96 and L=128**, where the mean importance weight does not exist. So the transport is the better-conditioned of the two everywhere tested; what degrades faster is its *scaling*, not its absolute quality. Important context for how G3 is read. | CLOSED |
| G5 | Six manuscript passages rewritten: abstract, the k-hat convention subsection, the old Sec. V.C (replaced by two subsections), two discussion paragraphs, and the conclusion. Backup main_backup_20260813_preedit.tex SHA256-verified with fc /b zero difference. Manuscript 24 -> 26 pages, three passes, exit 0, zero errors, zero overfull, zero undefined refs or citations. New Fig. and Table added; the two Appendix H `[pending]` placeholders verified still present and untouched. | CLOSED |
| G6 | **Hypothesis under test, and the theory now predicts it FAILS.** My conjecture: the transport is local (shells NN1, NN4) with V-independent shared parameters, so a fixed-range transport captures a shrinking fraction of the relevant correlations as xi grows with L, which would make enlarging the receptive field lower the exponent (superseded value 1.404; the refit is **1.38(2)**). Agent I's folded Prediction (iii) says the opposite: enlarging the receptive field at fixed budget will **not** reduce the critical excess, because the excess sits in a frozen large-scale channel that a wider local stencil cannot reach within the same kernel budget. **The manuscript now carries both**: the Discussion still lists longer-range/multiscale transport as a next target while Prediction (iii) predicts it will not help. Agent G's running warm-start experiment decides between them, and either outcome is publishable -- confirmation validates the mechanism, refutation restores my capacity explanation. Do not resolve this by argument. | OPEN -- decisive experiment running |
| G7 | n_step lever: the 1/n_step law is already verified in the NE channel from existing data. Whether SNF benefits is undecidable without retraining (~22 h GPU, staged, not run). | OPEN |

---

## H. Gap closure                                         owner: agent H -- COMPLETE

Files: theory/gap_closure.tex (13 pages, compiles standalone AND as \input,
zero errors, zero overfull), theory/gap_closure_notes.md, theory/gap_checks/
(three CPU check scripts, all passing, evidence only).

| gap | outcome |
|-----|---------|
| E-r2b, general-N branch minimality | **CLOSED by proof, for all N.** A strict scaling lemma excludes winding and mirror critical points. **Crucially, for N >= 5 winding local maxima genuinely exist**, so the enumeration at N=2,3 was not merely incomplete -- a purely local second-order argument could never have sufficed, and a global argument was actually required. The logarithmic branch shift is proved along with it. |
| E-r2a, degenerate strata | **CLOSED.** At repeated singular values the maximizer is block-scalar and frame-independent, so the SVD ambiguity really does cancel as claimed. Uniqueness fails at exactly three places: {delta = pi, R_0 > 1}, the N=2 equal-spectrum circle, and corank >= 2. |
| C-r2a, C^1 continuation of the rho-gate | **CLOSED, and the gap partly dissolved as suspected.** The rho^2-gated layer is C^{1,1}, and the gate exponent is optimal in both directions. Separately, the change-of-variables identity needs only local bi-Lipschitz regularity, so a.e. differentiability suffices -- **proved, not asserted**, which was the condition I set. |
| A22, ergodicity | **CLOSED.** Explicit Doeblin minorization: the reflection kernel has density bounded below, |u' - u|^{-(n-2)} >= 2^{-(n-2)}, giving Harris recurrence and in fact uniform ergodicity. The uniformly drawn reflection direction is what supplies it, as expected. |
| A21, CP^{N-1} | **CLOSED by a five-line self-contained Codazzi proof** that CP^n admits no totally geodesic hypersurface. The ladder entry no longer depends on citing the CEPS classification. |
| A19, Hurwitz | **ADJUDICATED: not an independent proof.** The division-algebra fact is an endpoint equivalence, a corollary rather than a second route, so it should be presented as intuition or dropped -- not as a second proof. **However, agent H supplied an actual independent second proof: a new ideal/Jacobi argument that generalizes to every compact simple group, not just SU(N).** |

**H1**: the CP^{N-1} entry can now be self-contained; the CEPS citation stays
as attribution but is no longer load-bearing.  CLOSED.

**H2 -- priority checked, and the trap was real. CLOSED as classical.**

The generalization is **not new**, and the check turned up something better
than a near miss: **CEPS themselves state the general theorem**.  Their
Theorem 3.3, attributed to Iwahori 1966, covers all irreducible Riemannian
symmetric spaces, and their Corollary A.12 already draws the algorithmic
no-go for every irreducible compact symmetric target -- Appendix B is merely
the SU(N) specialization.  Five independent sources carry the geometry:
Iwahori 1966, Chen-Nagano 1978, Onishchik 1980, Leung 1974, Tsukada 1996.
The ideal/Jacobi proof itself was **verified correct**, but its core
mechanism (the normal direction generating an ideal) already appears in
Tsukada's 1996 published proof, so it survives only as an attributed
self-contained appendix, not as a new theorem.

**Wording hazard caught**: the statement is FALSE without irreducibility --
S^n x R is an explicit counterexample -- so any general phrasing must carry
the word "irreducible".

**Acted on immediately (main.tex, ~lines 1463-1481, plus two new bibitems).**
This was net positive for the paper, not just a retraction: the manuscript
had credited CEPS with only the SU(N) and CP^{N-1} cases, so it was
*understating* the result it depends on.  The passage now states the general
constant-curvature theorem with Iwahori and Chen-Nagano cited, flags
irreducibility with the counterexample, points at CEPS Theorem 3.3 and
Corollary A.12 rather than Appendix B alone, and notes that among compact
simple groups only SU(2) and SO(3) are constant-curvature -- which is a
sharper way to say why SU(2) is the last member than the Lie-triple-system
computation alone.  Backup `main_backup_20260813_preA19.tex` hash-verified.
Recompiled: 26 pages, exits 0/0/0, zero errors, zero overfull, zero undefined
references, zero undefined citations, zero multiply-defined labels, no null
bytes.

Sources the checker could not access directly, declared: Iwahori's original
conference volume, Chen-Nagano II behind a paywall (theorem number not
located), Onishchik 1980 in Russian, Leung 1974 original, and Sabinin 1970.
The verdict does not rest on them -- the CEPS source file alone contains the
general statement with attribution.

---

## ROUND 2 IN FLIGHT (launched 2026-08-13 ~08:20)

Still running from round 1: agent B (SU(2) numerics), agent D (SU(3) numerics).
Between them they own the two `[pending]` placeholders in Appendix H (F10),
which are the only structural blocker on submission.

| agent | assignment | rows | GPU |
|-------|------------|------|-----|
| F -- large-volume rewrite | Resolve the two k-hat conventions and decide what can honestly be reported for L=128; **settle whether the physics observables are compromised along with ESS, or whether being bounded functions saves them**; refit the exponents from raw work arrays with chain-aware errors, with and without L=128; test whether the SNF-vs-NE exponent difference is significant under correlated errors; produce the log-log figure; rewrite abstract 49-52 and 609-614, 658-662, 678-682 | G4, G5, F13 | none |
| G -- receptive field | Test whether enlarging the transport's receptive field lowers the 1.404 exponent, via more shells and via more smearing passes, with an epochs control to separate capacity from optimization. L in {32,48,64,96}, **L=128 deliberately excluded** because its estimator is unconverged. Must verify the invertibility bound rho_max is still respected once the neighbour count changes. | G6 | <= 3 GB |
| H -- gap closure | Close or refute the six declared gaps: general-N minimality of the branch shift; uniqueness on degenerate strata; C^1 continuation of the rho-gate (and whether a.e. differentiability suffices instead); ergodicity via Harris recurrence; a short CP^{N-1} proof or keep the citation; and whether Hurwitz gives an independent second proof or should be dropped | E-r2b, E-r2a, C-r2a, A22, A21, A19 | none |

Agent G carries the only chance of *fixing* the large-volume problem rather than
describing it.  Agent F carries the only outright correctness bug still in the
manuscript (a quoted L=128 ESS that is a function of sample size, not of the
sampler).  Agent H is the least urgent and the most likely to return "still
open", which is an acceptable outcome as long as it is stated.

---

## ROUND 3 IN FLIGHT (launched 2026-08-13 ~17:50, heartbeat monitor active)

Still running from earlier rounds: agent B (SU(2), Wolff z = -0.003(28) done, local
series accumulating), agent D (SU(3), 14/14 tests passed, heat-bath scan running),
agent G (receptive field, training since ~12:45).

| agent | assignment | closes | GPU |
|-------|------------|--------|-----|
| I -- varw theory | Derive the measured alpha_NE = 1.183(6) / alpha_SNF = 1.38(2) from work-fluctuation theory + BKT kernel dynamics. Static part must prove alpha=1 is forced at equilibrium (smooth specific heat), so the excess is dynamical (cross-step energy covariance, tau_E ~ xi^{z_E}, needs z_E ~ 0.37 -- test against the project's own tau_int data). Must also explain why the beta 0.85->1.25 series is extensive despite crossing the BKT point, rank three mechanisms for alpha_SNF > alpha_NE, and issue four falsifiable predictions (sweeps-per-step, n_step, receptive field, gap). | G2/G3 upgrade from measured to understood | none |
| J -- sector tail | Close the manuscript's last "undetermined": prove the transport's sector-preservation bound (delta_max from rho_max=0.24, crossing set confined to near-critical links), derive the sector-mismatch component of the weight distribution, then measure on paired (W, config) samples whether the extreme weights live in mismatched winding/vorticity sectors, and whether the annealed sector distribution lags the beta=1.12 equilibrium. Either verdict (topological or spin-wave) closes the sentence. | the "spin-wave, vortex, or winding" sentence | <= 2 GB |
| K -- TeX integrator | Archive note to submission grade: add gap_closure to the wrapper, merge three bibliography sources into one su2_note.bib (dedup by DOI/arXiv), resolve the 8 cross-document refs standalone, kill the ~32 overfulls via onecolumn, three clean passes. Appendix H fill-in macros (SU(2) side hard-filled from scan_summary.json: z = -0.0031 +- 0.277, worst literature pull -2.25 sigma over 15 comparisons; SU(3) side TODO macros). F1 z-gap figure script tolerant of missing series; F2 three-way table. May not touch main.tex. | F1, F2 partial, archive note, placeholder infrastructure | none |

Heartbeat: background monitor, 12 beats x 25 min, reporting refs/21, su3 scan count,
su2 local count, receptive-field JSON presence, free VRAM.

Honest classification recorded this round: eps-bar group-independence is NOT
provable (training-dependent; the provable fragment is the single-site radial
representability lemma, folded into I/J context); asymptotic persistence of the
exponent gap is NOT decidable from V <= 16384 and stays an explicit empirical
statement in the text.

---

## ROUND 4 IN FLIGHT (launched 2026-08-13 ~21:35, heartbeat restarted as HEARTBEAT2)

Still running: B (SU(2) local), D (SU(3) scan), G (receptive field), I (varw theory,
tex on disk), J (sector tail, tex on disk). Refs 19/21; the two missing are Wolff
L=128 beta 1.25/1.40, creeping under GPU starvation.

| agent | assignment | closes | GPU |
|-------|------------|--------|-----|
| L -- reference rebuild | Full SNF-vs-chain-aware pull matrix (both kernel families + family-vs-family); rebuild manuscript MC-ref table columns with chain-aware values, dagger the two legacy L=128 cells rather than silently mixing generations; adjudicate F14 (L=96 chi -2.3 sigma): drift check, tau_int window, jackknife-vs-bootstrap on the reference side; k-hat, segment stability, family swap on the SNF side; look-elsewhere quantified. May edit main.tex tables with backup + all-zero recompile. | rebuild, F14 | none |
| M -- first SU(N) SNF training | First end-to-end training of the new transports: tiny SNFs for SU(2) and SU(3) PCM (L=16 or 12), matched protocol vs U(1); NE baseline = transport set to identity. Unbiasedness pulls vs tonight's su2/su3 equilibrium references; Jarzynski unit-mean check; headline: eps^2 = var(W)/(V d) ratios across d = 1, 3, 8 -- the first data point on the 1:3:8 conjecture (C11/E16). Refutation as valuable as confirmation. | E-r2d, C-r2c partially, tests C11/E15 | <= 2.5 GB, gated |

---

## Convergence criteria for the loop

The loop stops when, and only when:

- no row is OPEN or RUNNING
- every FAILED row has a stated reason and either a fallback or an explicit
  admission in the manuscript text
- theory/su2_note.tex compiles three times cleanly
- no numerical claim in the text lacks an error bar
- no citation is unverified

## Standing constraints for every round

- Never kill, stop, or interrupt any process. Ever.
- Per-agent budget: <= 4 GB VRAM and <= 4 GB RAM, measured not estimated.
- Long jobs go in the background with their own console, never in the foreground.
- Write UTF-8; verify no null bytes after every file write.
- Agents create new files only; they never edit each other's files.

---

## 2026-08-13 evening -- TeX integration round            owner: integrator agent

Scope executed: assemble the archive note (F5 family), build the Appendix-H
pending-number infrastructure (feeds the F10 placeholders), produce F1/F2
from the data that exists now, touch nothing owned by another agent
(cluster_obstruction.tex, transport_su2.tex, transport_sun.tex,
gap_closure.tex, su2\*, su3\*, main.tex all read-only), touch no process.
CPU only.  Every file written this round verified UTF-8 with zero null
bytes; the checker is built into theory/build_su2_note.py and it also
caught one PowerShell ">"-redirect UTF-16 accident in a scratch report
file, repaired to UTF-8 (reaffirmed rule: write files from python, never
via PowerShell redirection).  D:\thermohmcsnf2d is not a git repository,
so "commit the outputs" = files written in place next to their scripts.

### F5 archive note -- CLOSED (two listed display overfulls remain, below)

Canonical build: `python theory\build_su2_note.py` = clean, pdflatex,
bibtex, pdflatex x2, plus an automatic verification pass that diffs the
aux for fixpoint (it was at fixpoint: zero lines changed).

| statistic | before (twocolumn log, this morning) | after (this round) |
|---|---|---|
| layout / content | twocolumn, 23 pp, 3 of 4 files | onecolumn preprint, 76 pp, all 4 files incl. gap_closure as Appendix D |
| errors | 0 | 0 (all passes exit 0) |
| undefined references | 8 (5 unique cross-doc labels) | 0 |
| undefined citations | 21+ unique keys, no backend | 0 (54 keys, all bibtex-resolved) |
| multiply-defined labels | 0 | 0 |
| overfull boxes | 32 | 2 (both oversized displays, listed) |
| bibliography | A's inline thebibliography only | merged su2_note.bib, 55 entries, apsrev4-2 |

Wrapper-side mechanisms (agents' files untouched):
- The four files' guarded theorem environments coexist: every guard tests
  c@proposition and the wrapper defines the shared-counter environments
  first.  224 labels, disjoint prefixes (app:*, app:su2t*/eq:su2t-*,
  sec:sun-*/eq:sun-*, *:gc-*), no collisions.
- \appendix before the inputs, so local equations number (A1),(B2),...
  and can never be confused with the companion's plain numbers below.
- Bibliography (F5d CLOSED): su2_note.bib merges [A] the 25-entry BibTeX
  block in cluster_obstruction_notes.md, [E] transport_sun_refs.bib (20),
  [C] the commented block ending transport_su2.tex (1 new key:
  Chamness2024TrivializingO3), [H] gap_closure.tex's 5 new keys, [M] the
  five keys only main.tex defines (Albergo2019FlowMCMC, Crooks1999,
  Luescher2010, JarzynskiTargeted2002, VaikuntanathanJarzynski2008), plus
  EFGS1992 for the Appendix-H fill.  Ten duplicated works deduplicated by
  DOI/arXiv id (richest fields kept; decisions in the bib header); zero
  duplicate keys, zero same-work-different-key pairs, both checked
  mechanically on every build.  The ACTIVE inline thebibliography turned
  out to be in agent A's file (C's \bibitem block is commented out); it is
  discarded at \input time by \let-ting thebibliography to verbatim.sty's
  discarding `comment` environment inside a group around that one \input,
  restored automatically for the real .bbl.  Abbott2023ArbitraryDim
  converted article->misc (arXiv-only; apsrev4-2 hard-errors on
  journal-less articles).  bibtex ends with zero errors, one benign
  warning (missing "number" in Caselle2022NE, JHEP style).
- Cross-document references (F5a CLOSED): the eight refs in
  transport_su2.tex (eq:angular-transport x1, eq:jacobian x4,
  eq:kernel-heat x1, eq:snf-work x1, app:map-proof x1) resolve through
  wrapper-side \@namedef label records frozen from the companion's
  compiled main.aux: (6), (7), (10), (12), Appendix B.  (\newlabel itself
  is preamble-only and errors in the body -- cost one debug cycle.)  A
  footnote on the now-standalone title page declares the convention;
  rendering verified in the extracted PDF text ("(7) of the main text",
  "Appendix B of the main text", footnote on p. 1).  If main.tex is
  recompiled and numbers move, update the five \@namedef lines.  F5b:
  already re-adjudicated by F11 (app:map-proof exists in main.tex); the
  standalone case is covered by the same fallback.
- Overfulls (F5c CLOSED, 32 -> 2): onecolumn removed 30; wrapper-side
  \emergencystretch=3em removed the residual paragraph ones;
  \allowdisplaybreaks plus giving the title page its own \clearpage
  removed an overfull \vbox (an author \thanks was tried first and
  revtex4-2 silently dropped its text -- do not use \thanks for this).
  Survivors, unfixable from the wrapper, with proposed one-line fixes for
  their owners in round 3:
  1. transport_su2.tex:489-499, eq:su2t-stoutJ, 78.9pt too wide (three
     formulas on one display line) -- owner C: split into two rows.
  2. gap_closure.tex:1215-1220, eq:gc-fscurv, 130.9pt too wide
     (Fubini-Study curvature tensor on one line) -- owner H: break the
     bracket across two rows.

### F10 placeholders -- infrastructure ready; row stays OPEN (blocked on B/D)

theory/appendixH_pending_fill.tex: macro block + drafted replacement
paragraph in the manuscript's voice + hedged variants in comments
("frustration O(10%)" vs "surprisingly small"; "z gap ~2" vs "SU(3) scan
bounds z rather than measures it") + paste workflow.  Compile-checked by
theory/appendixH_fill_smoketest.tex (zero errors).  main.tex NOT edited.
- HARD-FILLED (measured, su2/out5/scan_summary.json): \zWolffSUtwo =
  -0.003 +- 0.277 over xi_2nd in [3.07, 13.6] (five points to L=128);
  \nEFGSCompare = 15; \worstEFGSPull = -2.25 sigma (E2 at L=32,
  beta=1.80).
- TODO macros, one line each: \frustFracSUtwoRefl (D6, exact 0 demanded),
  \frustFracSUtwoWrongK (D7), \frustFracSUthree / \betaFrustSUthree /
  \frustFracSUthreeSub (D8), \zHBSUthree / \zGapSUtwoSUthree (D10, B9).
- EFGS identified from the su2 sources themselves (pcm.py:25-30,
  run_su2_scan.py:53-61): Edwards, Ferreira, Goodman, Sokal, Nucl. Phys.
  B380 (1992) 621 [hep-lat/9112002]; verified against arXiv and DOI
  10.1016/0550-3213(92)90262-A on 2026-08-13.  \bibitem ready to paste;
  BibTeX already in su2_note.bib (key EFGS1992).  Hedge context: EFGS
  measured z_int,M2 = 2.0 +- 0.15 for the O(4) single-site heat bath.

### F1 headline figure -- RUNNING (built from current data; rerun as data lands)

theory/fig_zgap.py -> fig_zgap.pdf / fig_zgap.png + fig_zgap_caption.txt
(the sidecar lists every file found, used, superseded, or skipped).
Series and weighted log-log fits (slope errors PDG-scaled by
sqrt(chi2/dof) when chi2/dof > 1):
- SU(2) Wolff, 5 pts: z = -0.18 +- 0.28 (chi2/dof = 130/3; consistent
  with out5's official -0.0031 +- 0.2775).  Note: the out\ L32 runs at
  24k measurements supersede out5's 3k-measurement versions.
- SU(2) local Metropolis, 4 pts (out\, out6\): z = +1.34 +- 0.17.
- SU(3) CM heat bath (n_or = 0), 1 pt: no fit yet.
- SU(3) CM heat bath + 1 OR, 5 pts: z = +1.67 +- 0.05 (agent D's
  zfit_hb_or.json says 1.684 +- 0.026 -- agrees).
Dedup rule per (algo, L, beta): most measurements, tie -> newest file;
unreadable/partial JSONs are skipped and listed (safe against in-flight
writes).  Plot rules honored: no title, panel tag above the frame,
log-log, simple legend, vector PDF + 300 dpi PNG.

### F2 three-way table -- CLOSED

theory/table_threeway.tex (booktabs, caption included): cluster update
(Wolff k_eff = 1 reflection / impossible, CEPS-Iwahori), exact one-shot
heat bath (quaternion norm / Cabibbo-Marinari subgroups), staple
direction (rho*Omega free / SVD + det-phase branches).  All \cite keys
exist in BOTH main.tex and su2_note.bib, so the file drops into either
document; Sigma = rho Omega is defined in the caption because main.tex
does not use Sigma elsewhere.  Compile-checked in the same smoke test.

### One-line edits remaining when the numerics land

- [ ] D6/D7/D8: edit the five frustration TODO macro lines in
      theory/appendixH_pending_fill.tex.
- [ ] D10 (+B9): edit \zHBSUthree and \zGapSUtwoSUthree.
- [ ] Choose hedge variant (i)(a)|(i)(b) and (ii)(a)|(ii)(b); splice.
- [ ] Paste macro block + paragraph into main.tex, replacing "Two
      numerical certificates are in preparation..." through "...lengths
      \emph{[pending]}." including both PLACEHOLDER comment blocks.
- [ ] Add the EFGS1992 \bibitem to main.tex's thebibliography.
- [ ] Recompile main.tex three times; expect zero undefined citations.
- [ ] Rerun theory\fig_zgap.py (annotations and caption self-update);
      rerun theory\build_su2_note.py if the note changed.
- [ ] su2_numerics.tex / su3_numerics.tex are picked up automatically by
      the wrapper's IfFileExists hooks when they appear.
- [ ] Round-3 nits for owners: C rewraps eq:su2t-stoutJ, H rewraps
      eq:gc-fscurv (kills the last two overfulls).  F17 repackaging still
      "do last", unchanged.

### Row status changes from this round

F5 CLOSED - F5a CLOSED - F5b CLOSED (subsumed by F11) - F5c CLOSED
(32 -> 2, survivors listed with owners) - F5d CLOSED - F2 CLOSED -
F1 RUNNING (live figure, rerun on data) - F10 placeholders OPEN, still
the submission blocker, but filling is now one line per number.
F10 label-prefixing row: measured result -- the four theory files' 224
labels use disjoint prefixes and collide neither with each other nor
with main.tex; nothing to prefix for the archive note.  F6 partially
advanced (every merged bib entry carries its source agent's verification;
EFGS1992 verified this round); F7 unchanged (writing round).

---

## 2026-08-13 night -- reference rebuild + F14 (agent L)

Full findings: `C:\Users\mxq\Desktop\eft\output\transfer\REBUILD_REPORT_20260813.md`
(+ machine outputs in `transfer\rebuild_20260813\`).  No process touched.

**Rebuild row -- CLOSED (tables), with two ref-generation defects found.**
Pull matrix vs chain-aware refs: high-stat SNF N=24, worst -3.61 (L=32 chi),
tails 10/3/1 beyond 1/2/3 sigma (Gaussian expects 7.6/1.1/0.06); NE N=18,
worst +2.50, 7/2/0.  Two-family agreement where both kernels are valid
(L=16/32, N=12): worst +1.71 sigma -- unrelated dynamics agree.  Manuscript
Tables IV-VIII rebuilt: the four beta_tar=1.12 MC-ref cells now quote
chain-aware values with delete-one-chain jackknife errors (wolff+localor
combined at L=16/32, localor at L=64/128; headline: L=128 chi ref 35.4(21)
-> 26.94(14)); pull rows recomputed; every other reference cell daggered
"legacy flattened-bootstrap; chain-aware update pending" -- generations
never silently mixed.  Narrative 97%/91% -> 98%/93% (recomputed, flagged).
Backups SHA256+fc/b verified; 3 clean passes exit 0/0/0, 26 -> 26 pages,
zero errors/overfulls/undefined refs/undefined cites; both Appendix H
[pending] placeholders untouched; all edits UTF-8, zero null bytes.

**NEW DEFECT (blocks two-family refs at L>=64): wolff L=64 and L=128
b1.12 JSONs are unthermalized** -- drift z(q1-q4)/z(trend) on E/V = +98/-119
and +2257/-2581 (L=128 first half at E/V=-1.31, chi=368, cv~1220).  Cause:
n_therm = max(500, 6L) single-cluster flips is far too short from a hot
start (clusters tiny at the hot end of the ramp).  Excluded for cause from
all combinations; regenerate with a longtherm-style schedule.  OPEN.
Also: localor L=128 b1.25/b1.40 show residual |m| drift (trend z = +5.5 /
+3.5, drift > the mag jackknife error) -- kept OUT of the tables
(provisional); wolff L=128 b1.25 (~90/160), b1.40 (~100/160), wolff L=96
(~40/200), wolff L=64 b1.00/b1.25 still running -- untouched; wolff L=48
b1.12 and localor L=64 b1.25 died of CUDA OOM, need requeue.  OPEN.

**F14 -- CLOSED as SNF-side estimator effect (small); reference exonerated;
not pure look-elsewhere.**  L=96: SNF chi 15.478(362) (configs_eta_v2,
N=50176, khat 0.4750, ESS 3.8%) vs localor chain-aware 16.347(89) = -2.33
sigma.  Reference passes everything: drift |z|<=1.6; tau_int(E,|m|,|m|^2)
= 0.50-0.52 gaps (80-sweep gap); jackknife = chain bootstrap to 0.3%; ref
r(L) smooth while SNF r(L) breaks at L=96.  SNF side: PSIS-smoothed chi
shifts +0.02 sigma (tail NOT responsible); errors honest (block scan +
28-segment sem agree); BUT the chi channel is collectively low: pulls
-0.44/-3.61/+0.91/-1.78/-2.33/-0.58 at L=16..128, and the L=32 case
(khat~0.02, weights benign, two streams agree) decomposes into first-half
-4.87 / second-half -0.96 -- an early-stream variance deficit, consistent
with F15 (slow prior-pool equilibration).  Look-elsewhere: P(>=1 |pull|>=2.3)
= 27.8% (N=15) / 40.6% (N=24), so -2.3 alone is unremarkable; but
P(>=1 >= 3.61 of 24) = 0.73% -- the L=32 chi is not chance.  Action items:
burn-in/pool-refresh-aware estimates for fluctuation observables (dropping
the first half: L=32 -> -0.96 sigma, L=96 -> -1.58 sigma); family-swap
confirmation at L=96 when the running wolff ref lands (at 16/32 the swap
moves chi pulls by <=0.9 sigma).

**Narrative supersession (OPEN, writing round):** main.tex ~949-976 quotes
-4.35 sigma (L=32 E), -2.58/+2.67 (L=16/32 |m|) vs the old 384-chain
flattened-bootstrap reference and says chain-aware errors "cannot be
reconstructed"; vs the new refs these are -0.98/-1.65/+1.09 -- the
"unresolved common-reference comparison" resolves as a legacy-reference
artifact.  Figures fig_physics_observables / fig_app_susceptibility_beta112
/ fig_app_exactness_raw_reweighted still draw legacy reference curves
(L=128 chi line moves 35.4 -> 26.9); regenerate at F17 repackage.
G4's "L=128 observables agree to <=1.1 sigma" statement survives
(L=128 pulls -0.64/+0.19/-0.58).

---

## 2026-08-13 night -- manuscript fold of I (varw) and J (sector) + narrative
## retraction                                       owner: integrator agent

Scope: fold `theory/varw_criticality.tex` and `theory/sector_tail.tex` into
main.tex; retract the superseded -4.35 sigma narrative per
`transfer\REBUILD_REPORT_20260813.md` section 6.  Only main.tex edited.  No
process touched, no GPU, CPU + pdflatex only.  Backup
`main_backup_20260813_231927_prefold_varw_sector.tex`, SHA256
860AE196...C7AEC4 on both copies and `fc /b` "no differences encountered".
main.tex is pure ASCII, zero null bytes, before and after.

**Note on file state when read**: every file in `theory\` carried the identical
mtime 2026-08-13 23:03:51 (as did main.tex and
table_varw_scaling_20260813.tex), which looks like a bulk sync rather than
authorship.  `sector_analysis\logs\q2_wolff_L64_b102.log` was being written at
23:14 while this round ran, i.e. J's Wolff reference queue is still live.

### Job 1 -- varw_criticality.tex folded as Sec. V D "Origin of the
### super-extensive work variance".  CLOSED (fold), source judged sound.

New subsection between sec:varw-scaling and sec:l128-tail-main, with
eq:varw-covariance (16), eq:varw-zE (17), eq:varw-master (18) and label
sec:varw-mechanism.  Folded: the exact two-time-covariance identity; the
static alpha = 1 bound with the flat repo C_v(1.12;L); the parameter-free
off-critical calibration (8.98 vs 9.18); the required z_E = 2(alpha-1) =
0.366(12) against the project's measured tau_int,E 3.59(10) -> 4.20(12), i.e.
z_E^eq = 0.075(45); the frozen-vortex-channel master formula with
a = kappa ln(L/ell_f), kappa = 0.044(5), ell_f = 10(2) and its reconstruction
(slope 1.187 vs 1.183(6); var W(128) 40.3 vs 41.53(14)); the crossing-series
explanation; the SNF-vs-NE excess ranking with (iii) log-Jacobian excluded;
all four predictions stated as predictions; and an explicit derived / modeled /
fitted separation.  Four new bibitems, all cited: Kosterlitz1974,
KennaIrving1997, AHNS1980, JelicCugliandolo2011 (verification inherited from
agent I's note, which states journal/volume/page were checked 2026-08-13).

NOT folded, with reasons:
- The source's sentence "excess defined with respect to each method's own
  L=16 baseline" does not describe its own table.  The numbers are
  Sigma - Sigma_fast, and Sigma_fast is L-dependent for NE (6.8 -> 7.9, from
  the measured tau_E) but held at the constant 0.5 for SNF.  The conclusion is
  robust (letting the SNF fast part grow proportionally moves excess_SNF(128)
  8.0 -> 7.9, ~1%), so the ratio row was folded but the mis-stated definition
  was not; the manuscript says "over their own fast components".
- The quantitative KZ-vs-linear-response budget for the crossing series
  (1.2 + 1.1 vs measured 2.2-2.7) is order-of-magnitude with a +-30% split by
  the source's own admission.  Only the qualitative two-reason explanation was
  folded, supported by the measured tau_int,E(1.25) = 3.09/3.10.
- "ESS ~ e^{-var W}" (source Sec. varw-static) is missing the /N; for
  lognormal weights ESS/N = e^{-var W}.  Not folded.
- z_E^eq = 0.075(45): the error bar is NOT reproducible from the two quoted
  tau_int values.  Two-point propagation gives +-0.019; a four-point OLS over
  L = 16/32/64/128 gives 0.080(12).  The quoted 0.045 is conservative in the
  direction that WEAKENS the refutation, so it was folded as stated (the
  exclusion is >= 6 sigma either way).  Flagged for agent I to reconcile.
- Length: the brief asked for ~0.75-1.5 columns; the delivered subsection is
  ~2.0 columns after one trim pass.  Reaching 1.5 would have meant dropping
  requested content (one of the four predictions, or the off-critical
  calibration, or the crossing-series explanation).  Recorded, not hidden.

Soft tension to watch, NOT edited: main.tex's discussion still lists
"longer-range or multiscale transport" as a next algorithmic target, while
folded Prediction (iii) predicts a larger receptive field will NOT reduce the
critical excess.  Both statements now stand in the paper; agent G's running
experiment decides.  Same tension as row G6, which still quotes the superseded
1.404 rather than the refit 1.38(2).

### Job 2 -- sector_tail.tex folded.  Verdict: NOT topological (spin-wave /
### local).  Source's own \StVerdict macro is UNDEFINED -- read carefully.

**The source does not state a verdict in words.**  `analyze_sectors.py` has no
`StVerdict` in `write_macros`, so `sector_tail.tex` renders "The measured
answer: [pending]".  What the source DOES state is a decision rule
pre-registered in the tex, and all three of its inputs are measured in
`sector_analysis/out/sector_results.json`.  Applying the rule as written:

| pre-registered criterion for "topological" | measured | verdict |
|---|---|---|
| extreme weights concentrate in mismatched sectors | 0 of top-10/100/1000 wound vs 0.18/1.83/18.3 expected; n_v percentile 0.36 | fails |
| sector removal drops k-hat below 1/2 | 0.763 -> 0.776 (wound removed) -> 0.795 (central 80% n_v): rises | fails |
| chi2_sec an order-one fraction of dispersion | 1.9e-2 (winding), 1.8e-1 (n_v dec) vs chi2_tot = 2.54e3, i.e. 1e-5 - 1e-4 | fails |

All three fail the topological branch, by orders of magnitude and in the same
direction, so the rule returns **spin-wave (local)**.  Criteria (ii) and (iii)
need no external P_tar -- (ii) is a pure resampling test, (iii) is a
law-of-total-variance split of the realized weights -- so the missing Wolff
reference cannot flip them.  Note the sign prediction of Theorem 1 IS
confirmed (n_v 147 path vs 143.8 reweighted; Lambda_wind_nz = -5.76): the path
does lag in both topological channels, it just does not carry the tail.

**Partial-data caveat, stated in the manuscript text itself**: the scan is
`n_files: 1`, N = 100,352 -- ONE of the 28 stored chunks, not the
N = 2,809,856 stream (\StNeq and \StESSabs = 39.5 confirm this).  Absent from
the results JSON entirely: the Wolff equilibrium reference block and the
instrumented-trajectory block, hence \StWolffPnz, \StWindLag, \StNvWolff,
\StDetCrossMean, \StDetFrac, \StDetWind, \StStochFlips, \StMaxDth, \StInstrN,
\StFlipRatio, \StFracSafeCert, \StTopHundredDetCross, \StMarginTailLayerWolff
are all undefined.  `sector_tail_numbers.tex` was never copied into `theory\`.
So the manuscript folds the PROVED half of Part A (rotation bound, substep and
layer sector preservation, crossing-set measure bound, all from
rho_max = 0.24 with ckpt_bounds.json complete for all six volumes) and Part B
(exact decomposition), plus only the measured statistics that exist, and says
in the text that one chunk of 28 was scanned and the equilibrium cross-check is
still running.  No instrumented crossing rate was folded, since none is
measured yet.  The two figures of sector_tail.tex were NOT folded
(fig_transport_crossing.pdf does not exist; no figure regeneration this round).

Manuscript sentences updated (both "undetermined" sites found and changed):
Sec. V E end (was "The available ensembles still leave the spin-wave, vortex,
or winding-sector origin of the tail undetermined.") and the Discussion (was
"the available ensembles leave the spin-wave, vortex, and winding-sector
contributions to the tail unresolved.").  The Discussion text explicitly warns
against conflating this with the frozen vortex channel of Job 1: different
statistics, nothing measured identifies them.

### Job 3 -- -4.35 sigma narrative retracted.  CLOSED (the OPEN "narrative
### supersession" row of the agent-L entry above).

main.tex ~949-976 rewritten.  The passage was load-bearing: it is the
appendix's raw-vs-reweighted correctness evidence, and it argued "this looks
like a reference artifact but we cannot prove it, so we exclude it".  The
chain-aware rebuild proves it, so the logic is preserved and completed rather
than replaced.  -4.35 -> -0.98 (L=32 E/V), -2.58 -> -1.65 (L=16 |m|),
+2.67 -> +1.09 (L=32 |m|).  Removed: "a chain-aware reference uncertainty
cannot be reconstructed" and "retained as an unresolved common-reference
comparison and is excluded from the correctness evidence".

**Caught while editing**: swapping the number alone would have left a false
sentence.  "The largest corrected residual is the L=32 energy comparison" is
no longer true -- against the new references the largest among these cells is
the L=32 susceptibility at -3.61 sigma.  The sentence was restructured to name
it, with the F14 early-stream decomposition (-4.87 / -0.96 by generation-order
half) locating it in the stream rather than the reference.
Two further narrative fixes: the Discussion no longer calls the L=32 energy
comparison an outstanding residual, and the "the value above" dangling
antecedent in the batch-resolved diagnostic was made explicit.  No other
narrative text quotes superseded reference values (grep for 35.4 / 384 /
flattened / legacy / the three sigma values: only these sites).

### Figures still drawn against superseded references -- FOR THE PACKAGING
### ROUND (F17), not editable here

1. `fig_physics_observables.pdf` (2026-07-27)
2. `fig_app_susceptibility_beta112.pdf` (2026-07-28) -- L=128 chi reference
   line moves 35.4 -> 26.9, about 4 sigma of the old error
3. `fig_app_exactness_raw_reweighted_20260809.pdf` -- now also inconsistent
   with the rewritten Job 3 text, which quotes chain-aware pulls while the
   figure still plots legacy ones.  This one is the most visible mismatch and
   should be regenerated first.

### Compile

Clean build both sides (aux/log/out deleted, three pdflatex passes):

| | before | after |
|---|---|---|
| exit codes | 0 / 0 / 0 | 0 / 0 / 0 |
| pages | 26 | 27 |
| errors | 0 | 0 |
| undefined references (passes 2-3) | 0 | 0 |
| undefined citations (passes 2-3) | 0 | 0 |
| overfull boxes | 0 | 0 |
| multiply-defined labels | 0 | 0 |

Pass-1 undefined counts (73/45 before, 89/51 after) are the fresh-aux
artifact only.  The two pre-existing warnings are unchanged in kind and
magnitude: the nameref \label warning, and "Float too large for page by
45.04085pt" (same float, line 1153 -> 1332 from the insertion).  Both
Appendix H `\emph{[pending]}` placeholders and both PLACEHOLDER comment
blocks verified present and untouched.

### Cross-document consequences for other agents

- **sec:l128-tail-main moved from Sec. V D to Sec. V E** (the new varw
  subsection took V D).  `theory/sector_tail_note.tex` freezes it as
  `{V\,D}` in its `\@namedef` block and must be updated.
- The four equation numbers the archive note freezes are **unchanged**:
  eq:angular-transport (6), eq:jacobian (7), eq:kernel-heat (10),
  eq:snf-work (12); app:map-proof is still Appendix B.  Verified against the
  stashed pre-fold aux in
  `build_artifacts_pre_fold_20260813\`.
- **Pre-existing defect, not caused by this round**: sector_tail_note.tex
  freezes `eq:population-identity` as (5); main.tex has had it at **(4)** both
  before and after this round.
- `varw_criticality.tex` and `sector_tail.tex` are NOT inputs of
  `su2_note.tex` (it inputs cluster_obstruction, transport_su2, transport_sun,
  gap_closure only).  main.tex's data-availability statement now says the note
  collects these derivations, which is true of the retained materials but not
  yet of the built wrapper -- add both files to the wrapper before packaging.
- F12/F17 unchanged: CHECKSUMS_SHA256.txt and PACKAGE_MANIFEST.csv are now
  further stale.  Repackage once at the end.

### Addendum (23:50) -- agent J's Part C inputs do not exist yet

Stronger than stated above.  `sector_analysis\out_wolff\`,
`out_wolff_gpu\` and `out_instr\` all exist and are **empty, zero files**.  So
the Wolff equilibrium references and the substep-instrumented trajectories were
never produced, not merely never aggregated -- the queue was still generating
(`logs\q2_wolff_L64_b102.log` live at 23:14).  Consequence for J: every
instrumented claim in `sector_tail.tex` Sec. ssec:st-meas and in its Verdict
paragraph ("the realized crossing rate is \StDetCrossMean dipole-local events
per trajectory", "no deterministic winding-label change occurs in \StInstrN
instrumented trajectories", the det-vs-stoch flip ratio, \StMaxDth,
\StFracSafeCert, \StMarginTailLayerWolff, and the whole "Does the path lag the
target?" paragraph's Wolff comparison) currently has **no data behind it**.
None of it was folded.

Acted on in main.tex: the folded sentence originally ended "...and there only
through a locally bound dipole; sector redistribution is carried by the
stochastic kernels."  That last clause needs a measured crossing rate to
support the Markov bound, so it was replaced by the fully proved structural
statement "...shifting the global winding label within a single layer would
require at least $L/2$ simultaneous link crossings."  The closing sentence now
also lists the crossing-rate measurement as outstanding alongside the remaining
chunks and the equilibrium cross-check.  The verdict is unaffected: it rests on
the weight statistics (k-hat under sector removal, chi2_sec, top-K
composition), all of which are measured on the scanned chunk and need neither
out_wolff nor out_instr.  Recompiled after the fix: 3 passes, exit 0/0/0, 27
pages, zero errors / overfulls / undefined refs / undefined cites, both
Appendix H placeholders intact, ASCII with zero null bytes.
