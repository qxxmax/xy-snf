# Notes: `cluster_obstruction.tex` (appendix on the non-generalizability of Wolff clusters)

Companion notes to `D:\thermohmcsnf2d\xy_snf\theory\cluster_obstruction.tex`.
Everything below reflects what is actually proved in the .tex file, what was
corrected relative to the sketch that was provided, and which references were
verified.

## 1. What the appendix proves (statement by statement)

* **Prop. 1 (embedded Ising model).** For any isometric ambient involution R
  preserving the target M (any k = dim V_-), the bond energy decomposes
  exactly as <phi+_x, phi+_y> + eps_x eps_y <phi-_x, phi-_y>; the induced
  Ising coupling is K_xy = beta <phi-_x, phi-_y>.

* **Prop. 2 (validity of the generalized single-cluster update).** For ANY
  admissible involution R (any k), the single-cluster update with bond
  probability p = 1 - exp(-2 max(K_xy, 0)) and cluster flip phi -> R phi
  satisfies detailed balance, with a complete Wolff-style proof (boundary
  non-activation factors exactly reproduce the Boltzmann ratio; internal
  factors cancel because |couplings| are flip-invariant). This separates
  *validity* (never the obstruction) from the *FK structure* (the actual
  obstruction). This point matters: CEPS's numerics used exactly such
  valid-but-frustrated updates.

* **Lemma (switching criterion).** R is FK-compatible (every configuration's
  coupling matrix can be gauged nonnegative by site-local signs) iff there is
  a single global sign function sigma: M -> {+-1} with
  sigma(phi) sigma(psi) <P- phi, P- psi> >= 0 for all phi, psi in M.
  Proof via signed-graph balance (Harary) + explicit embedding of an
  unbalanced even closed walk into a lattice cycle.

* **Lemma (separation).** If R is nontrivial and FK-compatible, then
  M* = {P- phi != 0} is disconnected. Proof: the normalized directions
  T = d(M*) in S^{k-1} form a symmetric set that splits as U u (-U) with U
  pairwise-acute; the closures of U and -U are disjoint, so T (hence M*) is
  disconnected.

* **Lemma (fixed sets).** Fix(R|_M) is a finite disjoint union of closed
  totally geodesic submanifolds (Kobayashi); removing components of
  codimension >= 2 cannot disconnect M; a codimension-1 component forces
  dR = (+1) + (-1 on the normal line), i.e. a genuine geodesic reflection.

* **Theorem (master criterion).**
  (a) k = 1 implies FK-compatible (standard Wolff, ferromagnetic embedded
      Ising model, full Edwards-Sokal structure);
  (b) FK-compatible + nontrivial implies Fix(R|_M) has a codimension-one
      totally geodesic component across which R|_M reflects.
  Hence: no codimension-one totally geodesic hypersurface in M => no
  FK-representable Wolff-type embedding at all.

* **Corollary (spheres).** On S^{D-1} the dichotomy is exact: FK-compatible
  iff k = 1. (The frustrated triple 0/80/160 degrees in a 2-plane of V- is
  realizable on the sphere; in general it need not be realizable on M --
  see "errors found" below.)

* **O(N) and SU(2).**
  - span_R SU(2) = H (quaternions, dim 4); span_R SU(N) = M_N(C) for N >= 3
    (Burnside + the phase omega*1 trick).
  - Re tr(U_x^dag U_y) = 2 u_x . u_y : SU(2) PCM = O(4) model exactly.
  - U -> -R U^dag R equals the ambient hyperplane reflection
    u -> u - 2(r.u) r on H (proof via the quaternionic Cayley-Hamilton
    identity V + V^dag = (tr V) 1); it is an involution, lies in SU(2),
    reduces to (u0, u) -> (-u0, u) at R = 1, and has k_eff = 1 in H.
  - Complete SU(2) algorithm with bond probability
    p = 1 - exp(min[0, -beta Retr(R^dag U_x) Retr(R^dag U_y)])
    for S = -beta sum Retr(U^dag U), and beta -> beta/2 in the exponent for
    S = -(beta/N) sum Retr with N = 2. Detailed balance from Prop. 2;
    ergodicity remark included.

* **SU(N >= 3), geometric proof.** Induced metric = bi-invariant metric;
  totally geodesic submanifold through g translates to a Lie triple system
  in su(N); explicit root-space computation: for m = r-perp with r
  diagonalized, X = E_jl - E_lj, Y = E_lk - E_kl, Z = i(E_jk + E_kj) give
  <[[X,Y],Z], r> = 2(lambda_j - lambda_k) != 0. Hence no codimension-one
  Lie triple system for N >= 3 (while for N = 2 every r-perp is one).
  With the master criterion: no FK-compatible embedding update for
  SU(N >= 3), for any admissible involution, of any k.

* **SU(N >= 3), algebraic proof (independent).** No hyperplane reflection
  Phi_r(X) = X - 2<r,X> r of M_N(C) maps SU(N) into U(N) for N >= 3:
  unitarity linearizes on the open set <r,U> != 0, extends to all of
  M_N(C) = span_R SU(N) by real-analyticity, forces r^dag r = 1/N, and
  collapses to the false identity Y + Y^dag = (2/N)(Re tr Y) 1.
  For N = 2 the same identity restricted to the true span H is exactly the
  quaternionic Cayley-Hamilton identity -- the proof pinpoints the escape.
  No linear-preserver classification is needed; as context, Marcus's
  classification and the eigenspace counts are given: C-linear involutions
  have k even; conjugate-linear involutions have k = N^2 exactly (real
  structure argument); the mu P U^dag Q family reduces to nu Q U^dag Q by a
  Schur argument, k = N^2 for every Q (bijection X = QY), and SU(3) with
  Q = 1 has nu^3 = 1 with V- = phase-rotated anti-Hermitian matrices
  (k = 9). det(-U^dag) = (-1)^N is presented as an illustration only.

* **Gauge theories.** The Z2 plaquette weight exp(K e1 e2 e3 e4) admits NO
  decomposition sum_P c_P [equal-within-blocks], c_P >= 0, over partitions P
  of the four links (cone/character proof: all constraint Fourier
  coefficients are >= 0; vanishing pair coefficients kill all four
  even-blocked partitions, which are the only ones feeding the four-link
  character). Sharpness: with SIGNED pair constraints a decomposition DOES
  exist (given explicitly); it is the plaquette shadow of duality and glues
  link differences along an arbitrary pairing, not gauge degrees of freedom.
  For non-abelian G the epsilon-reduction does not even exist (the flip is
  not a symmetry of the Wilson action; CEPS). Gauge obstruction is
  independent of and additional to the target-space obstruction.

* **Subgroup embeddings (Cabibbo-Marinari).** The SU(2)-block bond form is
  Re tr_2(h_x^dag M h_y) = 2 q_x^T L_A q_y with A = P_H(M) =
  (M + sigma2 Mbar sigma2)/2; the iH part of M drops out identically, so the
  realizable Q's are the 4-parameter conformal family a0*1 + sum a_k L_k
  (NOT general 4x4 matrices; see corrections below). Reflection at both
  ends survives iff A is a real multiple of 1, iff the bond form is
  proportional to the round-S3 PCM form; this fails on an open set of
  SU(N >= 3) configurations, producing epsilon-linear (field) terms and
  sign-indefinite couplings. Heat baths need only linearity of
  Re tr(h^dag W) in h, which always holds -- hence Cabibbo-Marinari works
  while cluster moves cannot.

* **Consequences.** 2D ladder: XY = O(2), O(3), SU(2) PCM = O(4) have Wolff;
  SU(N>=3) PCM, CP^{N-1} (N>=3; via CEPS's classification of involutive
  isometries of CP^{N-1}), and gauge theories do not. 2D pure gauge theory
  is exactly solvable (axial gauge, independent plaquettes; Gross-Witten)
  and useless as a testbed; the meaningful 2D testbeds are the
  asymptotically free sigma models. Meron-cluster / D-theory cluster
  algorithms evade the theorem by changing the configuration space; the
  D-theory literature explicitly cites the embedding no-go as motivation.

## 2. Errors / imprecisions found in the provided sketch (all corrected)

1. **"FK exists iff k = 1" is false as stated for general targets.**
   Counterexample in the appendix (Remark on the bent invariant circle in
   R^3): a nontrivial admissible involution with k_eff = 2 that IS
   FK-compatible. The robust statement is: k = 1 is sufficient; necessity
   holds in the intrinsic form "codimension-one totally geodesic reflection
   hypersurface" (and on spheres the two coincide exactly). The sketch's
   "i.e." conflated the ambient and intrinsic conditions.

2. **The naive 4-cycle argument (four vectors at 0/100/200/300 degrees) is
   incomplete.** It silently assumes the four V- vectors are simultaneously
   realizable as P- projections of points of M. True on spheres, false in
   general (same counterexample). The switching + separation +
   fixed-point-codimension chain replaces it. Also, only "no site-local
   sign absorption" (= no FK/Edwards-Sokal representation of the embedding)
   follows -- single-cluster detailed balance survives for any k, so the
   obstruction is to the cluster *representation*, not to the move's
   validity. This distinction is stated prominently.

3. **"span_R SU(N) = M_N(C) for N >= 2" is false at N = 2.** The span is
   the quaternion algebra H (dim 4); span = M_N(C) holds for N >= 3 only.
   (The naive k-count for the SU(2) flip in R^8 gives k = 4 = 1 + 3,
   split H / iH; the correct k_eff = 1 emerges only in the span H.)

4. **Bond probability formula.** "p = 1 - exp(-2 beta |a_x||a_y|)" is wrong
   without the alignment constraint: after gauging, bonds may only be
   activated between sites with equal gauged spins,
   p = (1 - exp(-2 beta |a_x a_y|)) * delta_{eps~_x, eps~_y}.

5. **Step 4 as stated is true but has a sharp boundary that must be
   declared.** With *signed* pair constraints, exp(K e1e2e3e4) DOES decompose
   with nonnegative weights: explicitly,
   e^{K e1e2e3e4} = e^K (1-p) + e^K p [ 1(e1=e2)1(e3=e4) + 1(e1=-e2)1(e3=-e4) ],
   p = 1 - e^{-2K}. The unsigned cone theorem requested in the sketch is
   proved as stated, and the remark explains why the signed variant is a
   duality shadow, not a gauge-field cluster algorithm. Omitting this would
   leave the appendix open to a one-line referee counterexample.

6. **Step 5: "Q_xy is a general real 4x4 matrix" is false.** The iH part of
   M decouples identically (quaternions have real trace and H is orthogonal
   to iH in the HS inner product), so Q = 2 L_{P_H(M)} lies in the
   4-parameter conformal family a0*1 + a.L. The conclusion (generic failure
   of R^T Q R = Q) survives.

7. **Step 5: "Q proportional to 1 iff M proportional to a unitary" is
   false in both directions.** M = 1 + iB (B in H) has Q = 2*1 without
   being proportional to a unitary; generic V in SU(2) is unitary with
   Q = 2 L_V far from 1. Correct statement: Q ~ 1 iff P_H(M) in R*1 iff
   the bond form is proportional to Re tr_2(h^dag h') (the round-sphere
   form) -- the honest "algebraic shadow" of the geometric criterion.

8. **Literature claim to verify:** "CEPS found embedding algorithms fail to
   remove critical slowing down for CP(N-1)". Not quite: the CP^3/CP^4
   numerics (z_exp ~ 2, no gain over Metropolis) are due to
   **Jansen and Wiese, Nucl. Phys. B370 (1992) 762**; CEPS proved the
   *classification* statement (no codimension-one involutive isometries of
   CP^{N-1}, N >= 3) and themselves measured z = 1.5(5) for the idealized
   codimension-2 O(4) algorithm. CEPS also caution that the Jansen-Wiese
   slowdown could partly reflect the difficulty of simulating the frustrated
   embedded model, not only the embedding geometry. The appendix reports it
   this way.

## 3. Gaps and scope limitations (stated honestly in the text)

* The no-go concerns Wolff-type *embedding* updates and their FK/
  Edwards-Sokal representations on the given configuration space M^Lambda.
  It does not (and cannot) exclude auxiliary-variable schemes on different
  state spaces: meron-cluster and D-theory constructions are exactly such
  escapes and are cited as verified examples.
* The CP^{N-1} entry of the ladder relies on CEPS's classification of the
  involutive isometries of CP^{N-1} (their Example 3, via Wigner's theorem);
  it is cited, not re-proved. The SU(N) case, which the manuscript needs,
  is fully self-contained.
* Ergodicity of the O(N)/SU(2) algorithms is argued at standard physics
  rigor (positive density of single-site clusters + one reflection connects
  any pair of spin values), not at measure-theoretic Markov-chain rigor.
* The classical theorems (Iwahori; Chen-Nagano; Tsukada) are cited with the
  hypotheses under which they are literally true (simply connected
  irreducible symmetric / naturally reductive spaces); the appendix's own
  SU(N) proof does not depend on them.
* Real-linear unitary-group preservers: no complete classification of
  R-linear preservers is claimed anywhere; the direct reflection theorem
  makes it unnecessary. Marcus 1959 covers the C-linear case.

## 4. Verified references (all confirmed against the published record)

Journal data checked via publisher/INSPIRE/MathSciNet/Project Euclid pages
during writing. BibTeX block:

```bibtex
@article{Wolff1989,
  author  = {Wolff, Ulli},
  title   = {Collective {M}onte {C}arlo updating for spin systems},
  journal = {Phys. Rev. Lett.},
  volume  = {62},
  pages   = {361--364},
  year    = {1989},
  doi     = {10.1103/PhysRevLett.62.361}
}
@article{WolffNPB1989,
  author  = {Wolff, Ulli},
  title   = {Asymptotic freedom and mass generation in the {O}(3) nonlinear sigma-model},
  journal = {Nucl. Phys. B},
  volume  = {322},
  pages   = {759--774},
  year    = {1989}
}
@article{SwendsenWang1987,
  author  = {Swendsen, Robert H. and Wang, Jian-Sheng},
  title   = {Nonuniversal critical dynamics in {M}onte {C}arlo simulations},
  journal = {Phys. Rev. Lett.},
  volume  = {58},
  pages   = {86--88},
  year    = {1987},
  doi     = {10.1103/PhysRevLett.58.86}
}
@article{FortuinKasteleyn1972,
  author  = {Fortuin, C. M. and Kasteleyn, P. W.},
  title   = {On the random-cluster model. {I}. {I}ntroduction and relation to other models},
  journal = {Physica},
  volume  = {57},
  pages   = {536--564},
  year    = {1972},
  doi     = {10.1016/0031-8914(72)90045-6}
}
@article{EdwardsSokal1988,
  author  = {Edwards, Robert G. and Sokal, Alan D.},
  title   = {Generalization of the {F}ortuin--{K}asteleyn--{S}wendsen--{W}ang representation and {M}onte {C}arlo algorithm},
  journal = {Phys. Rev. D},
  volume  = {38},
  pages   = {2009--2012},
  year    = {1988},
  doi     = {10.1103/PhysRevD.38.2009}
}
@article{BrowerTamayo1989,
  author  = {Brower, Richard C. and Tamayo, Pablo},
  title   = {Embedded dynamics for $\varphi^4$ theory},
  journal = {Phys. Rev. Lett.},
  volume  = {62},
  pages   = {1087--1090},
  year    = {1989},
  doi     = {10.1103/PhysRevLett.62.1087}
}
@article{CEPS1993,
  author  = {Caracciolo, Sergio and Edwards, Robert G. and Pelissetto, Andrea and Sokal, Alan D.},
  title   = {Wolff-type embedding algorithms for general nonlinear $\sigma$-models},
  journal = {Nucl. Phys. B},
  volume  = {403},
  pages   = {475--541},
  year    = {1993},
  eprint  = {hep-lat/9205005},
  doi     = {10.1016/0550-3213(93)90044-P}
}
@article{JansenWiese1992,
  author  = {Jansen, Karl and Wiese, Uwe-Jens},
  title   = {Cluster algorithms and scaling in {CP}(3) and {CP}(4) models},
  journal = {Nucl. Phys. B},
  volume  = {370},
  pages   = {762--772},
  year    = {1992},
  doi     = {10.1016/0550-3213(92)90430-J}
}
@article{CabibboMarinari1982,
  author  = {Cabibbo, Nicola and Marinari, Enzo},
  title   = {A new method for updating {SU(N)} matrices in computer simulations of gauge theories},
  journal = {Phys. Lett. B},
  volume  = {119},
  pages   = {387--390},
  year    = {1982},
  doi     = {10.1016/0370-2693(82)90696-7}
}
@article{KennedyPendleton1985,
  author  = {Kennedy, A. D. and Pendleton, B. J.},
  title   = {Improved heatbath method for {M}onte {C}arlo calculations in lattice gauge theories},
  journal = {Phys. Lett. B},
  volume  = {156},
  pages   = {393--399},
  year    = {1985},
  doi     = {10.1016/0370-2693(85)91632-6}
}
@article{GrossWitten1980,
  author  = {Gross, David J. and Witten, Edward},
  title   = {Possible third-order phase transition in the large-{N} lattice gauge theory},
  journal = {Phys. Rev. D},
  volume  = {21},
  pages   = {446--453},
  year    = {1980},
  doi     = {10.1103/PhysRevD.21.446}
}
@article{BietenholzPochinskyWiese1995,
  author  = {Bietenholz, Wolfgang and Pochinsky, Andrew and Wiese, Uwe-Jens},
  title   = {Meron-cluster simulation of the $\theta$ vacuum in the 2{D} {O}(3) model},
  journal = {Phys. Rev. Lett.},
  volume  = {75},
  pages   = {4524--4527},
  year    = {1995},
  doi     = {10.1103/PhysRevLett.75.4524}
}
@article{ChandrasekharanWiese1997,
  author  = {Chandrasekharan, Shailesh and Wiese, Uwe-Jens},
  title   = {Quantum link models: A discrete approach to gauge theories},
  journal = {Nucl. Phys. B},
  volume  = {492},
  pages   = {455--471},
  year    = {1997},
  eprint  = {hep-lat/9609042}
}
@article{BrowerChandrasekharanWiese1999,
  author  = {Brower, Richard C. and Chandrasekharan, Shailesh and Wiese, Uwe-Jens},
  title   = {{QCD} as a quantum link model},
  journal = {Phys. Rev. D},
  volume  = {60},
  pages   = {094502},
  year    = {1999},
  doi     = {10.1103/PhysRevD.60.094502}
}
@article{ChandrasekharanWiese1999,
  author  = {Chandrasekharan, Shailesh and Wiese, Uwe-Jens},
  title   = {Meron-cluster solution of fermion sign problems},
  journal = {Phys. Rev. Lett.},
  volume  = {83},
  pages   = {3116--3119},
  year    = {1999},
  eprint  = {cond-mat/9902128},
  doi     = {10.1103/PhysRevLett.83.3116}
}
@article{BeardPepeRiedererWiese2005,
  author  = {Beard, B. B. and Pepe, M. and Riederer, S. and Wiese, U.-J.},
  title   = {Study of {CP}({N}-1) $\theta$-vacua by cluster simulation of {SU}({N}) quantum spin ladders},
  journal = {Phys. Rev. Lett.},
  volume  = {94},
  pages   = {010603},
  year    = {2005},
  doi     = {10.1103/PhysRevLett.94.010603}
}
@article{Marcus1959,
  author  = {Marcus, Marvin},
  title   = {All linear operators leaving the unitary group invariant},
  journal = {Duke Math. J.},
  volume  = {26},
  pages   = {155--163},
  year    = {1959},
  doi     = {10.1215/S0012-7094-59-02615-8}
}
@article{Harary1953,
  author  = {Harary, Frank},
  title   = {On the notion of balance of a signed graph},
  journal = {Michigan Math. J.},
  volume  = {2},
  pages   = {143--146},
  year    = {1953}
}
@book{Kobayashi1972,
  author    = {Kobayashi, Shoshichi},
  title     = {Transformation Groups in Differential Geometry},
  publisher = {Springer},
  address   = {Berlin},
  year      = {1972},
  note      = {Theorem II.5.1}
}
@article{ChenNagano1978,
  author  = {Chen, Bang-yen and Nagano, Tadashi},
  title   = {Totally geodesic submanifolds of symmetric spaces, {II}},
  journal = {Duke Math. J.},
  volume  = {45},
  pages   = {405--425},
  year    = {1978},
  doi     = {10.1215/S0012-7094-78-04521-0}
}
@article{Tsukada1996,
  author  = {Tsukada, Kazumi},
  title   = {Totally geodesic hypersurfaces of naturally reductive homogeneous spaces},
  journal = {Osaka J. Math.},
  volume  = {33},
  pages   = {697--707},
  year    = {1996}
}
@incollection{Iwahori1966,
  author    = {Iwahori, Nagayoshi},
  booktitle = {Proceedings of the United States--Japan Seminar on Differential Geometry (Kyoto, 1965)},
  publisher = {Nippon Hyoronsha},
  address   = {Tokyo},
  pages     = {57--62},
  year      = {1966}
}
@article{Leung1974,
  author  = {Leung, Dominic S. P.},
  title   = {On the classification of reflective submanifolds of {R}iemannian symmetric spaces},
  journal = {Indiana Univ. Math. J.},
  volume  = {24},
  pages   = {327--339},
  year    = {1974},
  note    = {Erratum: ibid. 24 (1975) 1199}
}
@article{Milnor1976,
  author  = {Milnor, John},
  title   = {Curvatures of left invariant metrics on {L}ie groups},
  journal = {Adv. Math.},
  volume  = {21},
  pages   = {293--329},
  year    = {1976}
}
@book{Helgason1978,
  author    = {Helgason, Sigurdur},
  title     = {Differential Geometry, Lie Groups, and Symmetric Spaces},
  publisher = {Academic Press},
  address   = {New York},
  year      = {1978}
}
```

Verification notes: CEPS content (abstract, Sec. 3.1 Examples 3-5, Theorems
A.1/A.9/A.10/3.1-3.3, reference list) checked against the arXiv full text of
hep-lat/9205005; Jansen-Wiese abstract via INSPIRE (Nucl. Phys. B370, 762);
Marcus via Duke Math. J. / MathSciNet trail; Chen-Nagano via Project Euclid
(Duke Math. J. 45(2), 405-425, 1978); Tsukada via Osaka J. Math. repository
(33(3), 697-707, 1996); Kobayashi 1972 book statement (Thm. II.5.1) as quoted
in arXiv:0810.4413; Harary via journal record; Fortuin-Kasteleyn via
MathSciNet MR0359655 (Physica 57, 536-564, 1972); Kennedy-Pendleton and
Cabibbo-Marinari via INSPIRE (Phys. Lett. B156, 393 and B119, 387);
Gross-Witten from the published PDF (Phys. Rev. D21, 446); meron-cluster,
quantum-link, and D-theory papers via APS/arXiv pages (PRL 75, 4524;
NPB 492, 455; PRD 60, 094502; PRL 83, 3116; PRL 94, 010603); Leung title and
pages via J. Math. Soc. Japan reference list (Indiana Univ. Math. J. 24(4),
327-339). Exact page ranges not displayed by the sources were completed from
the standard citation forms of the same records.

Items deliberately NOT cited because verification was not completed:
Niedermayer's 1988 PRL on general cluster updating (a web search failed to
confirm the exact record during writing) and Rusakov's 1990 Mod. Phys. Lett. A
paper on 2D lattice gauge solvability (existence likely but record not
confirmed; Gross-Witten suffices for the statement made). Migdal 1975 and
Kandel-Domany-type generalized cluster frameworks are likewise omitted rather
than cited unverified.
