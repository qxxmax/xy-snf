# Gap-closure round: summary notes

Agent H deliverable. Companion to `theory/gap_closure.tex` (self-contained,
`\input`-able into a revtex4-2 appendix, compiles standalone; pure ASCII).
Created files only; no existing file was modified:

- `theory/gap_closure.tex` -- the proofs
- `theory/gap_closure_notes.md` -- this file
- `theory/gap_checks/check_gap12_phase.py` -- checks for Gaps 1, 1b, 2
- `theory/gap_checks/check_gap3_gate.py` -- checks for Gap 3
- `theory/gap_checks/check_gap46_wolff_ad.py` -- checks for Gaps 4, 6
- `theory/gap_checks/out_gap12.txt`, `out_gap3.txt`, `out_gap46.txt` -- outputs
- `theory/gap_checks/build/` -- scratch dir for the compile verification only

All numerics: CPU only, float64, numpy only, seconds of runtime, RAM well
under 2 GB, no GPU touched, no process interfered with.

Compile verification (MiKTeX pdfTeX 4.26, revtex4-2 4.2f):
- standalone `pdflatex gap_closure.tex`: three passes, exit 0, 13 pages,
  zero errors, zero undefined references, zero overfull boxes;
- `\input` into a revtex4-2 parent that pre-defines the guarded theorem
  environments (`build/wrapper_test.tex`, mimicking su2_note.tex/main.tex):
  exit 0, zero errors, zero overfull boxes; the only warnings are the
  expected undefined citations (8 keys), which resolve against the parent
  bibliography -- BibTeX for the 5 new keys is in the comment block at the
  end of gap_closure.tex, the other 3 (CEPS1993, Kabsch1976, Umeyama1991)
  already exist in the verified bibliographies.
- both files re-verified UTF-8 with no null bytes after every write.

## Status table (proposed ledger updates)

| row | was | now | anchor in gap_closure.tex |
|-----|-----|-----|---------------------------|
| E-r2b (det-phase branch, general N) | OPEN | CLOSED | Thm `thm:gc-global`, Prop `prop:gc-classify`, Lem `lem:gc-scaling` |
| E-r2b (minimal-norm log shift, general N) | OPEN | CLOSED | Prop `prop:gc-logshift` |
| E-r2a (degenerate strata) | OPEN | CLOSED | Lem `lem:gc-blocks`, Thm `thm:gc-degenerate` |
| C-r2a (rho-gate C^1) | OPEN | CLOSED | Thm `thm:gc-gate` (C^{1,1}, sharp), Prop `prop:gc-cov` + Cor `cor:gc-work` (a.e. suffices for exactness) |
| A22 (ergodicity) | OPEN | CLOSED | Lem `lem:gc-reflect`, Thm `thm:gc-minorization`, Cor `cor:gc-uniform` |
| A21 (CP^{N-1} entry) | OPEN (citation) | CLOSED (short self-contained proof; CEPS citation kept for provenance) | Thm `thm:gc-cpn`, Cor `cor:gc-ladder` |
| A19 (Hurwitz) | OPEN | CLOSED/DECIDED: corollary-equivalence, keep as remark; independent 2nd proof exists but is the ideal/Jacobi argument, not Hurwitz | Thm `thm:gc-simple` + verdict paragraph |

None of the six rows remains mathematically open. Details and exact
hypotheses below; honest caveats at the end.

## Gap 1 (E-r2b): determinant-phase branch, global for every N -- CLOSED

**What is proved.** For d_1 >= ... >= d_N > 0 (ties allowed) and
sigma = |arg det(A B^dag)| in [0, pi], the global maximum of
sum_i d_i cos(phi_i) subject to sum_i phi_i = sigma (mod 2pi) is exactly the
claimed branch: all-acute (branch A, F(lambda) = sigma) for sigma <= s_c,
one obtuse angle on the smallest singular value on the *decreasing* segment
of G (branch B) for sigma >= s_c. Uniqueness: unique maximizer for
sigma < pi; at sigma = pi the maximizer set is {phi*, -phi*}, i.e. the pure
flip (unique) iff R_0 = sum_{i<N} d_N/d_i <= 1, a mirror pair iff R_0 > 1,
and the exceptional circle iff N = 2 with d_1 = d_2. Consequently
`thm:sun-polar` of transport_sun.tex is correct as stated for all N and
extends verbatim to repeated singular values, and
`su3/transport_su3.py::_phase_solve` computes the global maximizer.

**Proof mechanism** (the previously missing global step): the box value
V*(s) = max{ sum d_i cos phi_i : phi in [-pi,pi]^N, sum phi_i = s } is even
and *strictly* decreasing in |s| (scaling a maximizer by t = s_1/s_2 < 1
strictly raises every nonzero cosine). This kills all winding and mirror
representatives at once; a boundary (KKT) analysis at phi_i = +-pi shows the
only box-boundary maximizer is the pure flip at sigma = pi; the interior
stationary points with <= 1 obtuse angle (exchange arguments, valid mod
2pi) are exactly the F/G families at exact sum sigma; existing lemmas of
transport_sun.tex (unimodality of G, second-order condition = decreasing
segment) then leave exactly one candidate for each sigma. Existence of a
maximizer finishes the proof -- no value comparison between branches is
ever needed.

**Why local analysis could not suffice**: for N >= 5 there are strict
*local* maxima with winding (all-acute, sum = sigma + 2pi; e.g. all d_i = 1,
theta_i = (sigma+2pi)/5 < pi/2). Any argument below global strength would
silently pass the wrong branch. This is Remark `rem:gc-winding`.

**sigma -> pi endpoint** (flagged in the assignment): the solution tends to
the pure flip iff R_0 <= 1; for R_0 > 1 the correct maximizer keeps
lambda_pi > 0 and "flip the smallest" is wrong by a finite amount
(example d = (1.2, 1.1, 1.0): true value 1.6638 vs flip 1.3). The
implementation's descending-branch bisection handles this correctly.

**Numerics (evidence, not proof)**: exhaustive stationary-point audit (all
obtuse patterns x all windings |s| <= N pi x both mirrors) for N = 2..7,
618 cases including exact ties, near-ties, tiny d_min, sigma at/near s_c and
pi: audit never beats the claimed value (worst excess 5e-9, at bisection
tolerance). Riemannian ascent on SU(3/4/5) from random starts: never beats
the closed form (worst 5e-13). Worked case d=(2,1.5,0.05), delta=0.98 pi
reproduces the quoted 1.61 advantage over det^{1/N}.

## Gap 1b (ledger's literal E-r2b): minimal-norm log branch shift -- CLOSED

For theta in (-pi, pi]^N with sum = 2 pi m, subtracting 2 pi from the m
largest entries (adding to the |m| smallest for m < 0) minimizes
||theta - 2 pi n|| over all integer n with sum n = m, for every N. Proof:
two strict exchange moves (any coordinate pair with n_j >= 1, n_k <= -1, or
any |n_j| >= 2) lower pi ||n||^2 - sum n_j theta_j by at least
2 pi - (theta_j - theta_k) > 0, so the optimum has n in {0,1}^N (resp.
{0,-1}^N), and the best m-subset is the m largest angles. Unique iff m = 0
or theta_(m) > theta_(m+1); the tied case is exactly the cut-locus
ambiguity of transport_sun.tex. Checked against brute enumeration
(||n||_inf <= 3), 72 spectra, N <= 6: exact agreement.

## Gap 2 (E-r2a): degenerate strata -- CLOSED

**Reduction extended**: all critical points of Re Tr(D M) on the
det-constrained coset, for D with repeated blocks and an r-dimensional
kernel, are block diagonal with each positive block of the form
(sqrt(d^2-lambda^2) J + i lambda)/d, J a Hermitian involution (the only
frame freedom), kernel block free, and lambda = 0 forced when r >= 1
(Lem `lem:gc-blocks`).

**The claim that was doing real work, now proved** (Thm
`thm:gc-degenerate`): at the *global* maximizer every degenerate block is
scalar -- because the optimal angle configuration has at most one obtuse
angle, sitting on the smallest singular value, which is automatically simple
whenever the obtuse branch is active (repeated smallest value forces
s_c >= pi, so branch A wins). Scalar blocks commute with the SVD ambiguity
A -> AQ, B -> BQ, so Omega is frame independent. Hence uniqueness holds on
ALL repeated-singular-value configurations with delta != pi -- including the
practically relevant near-ordered regime Sigma ~ c Omega_0, where the
maximizer is ~ e^{-i delta/N} A B^dag and stable.

**What uniqueness does NOT survive** (exact tie set):
1. {det Sigma != 0, delta = pi, R_0 > 1}: a mirror pair (the branch cut of
   the phase; real codimension 1);
2. the exceptional N = 2, d_1 = d_2, delta = pi circle;
3. {dim ker Sigma >= 2}: an SU(r)-torsor of maximizers (real codim 8).
On {dim ker = 1} (real codim 2) the maximizer IS unique (value sum d_i,
kernel phase fixed by the determinant), and any selection is continuous
there by upper hemicontinuity of the argmax (maximum theorem) -- even
though delta(Sigma) has no limit along the stratum. The tie-broken
selection (sgn(pi) := +) is measurable and SU(N) x SU(N)-equivariant.
Numerics: frame independence at a triple degeneracy to 2e-15; corank-1
uniqueness and the continuity rates 9e-3 / 9e-5 / 9e-7 for
d_min = 1e-2 / 1e-4 / 1e-6.

## Gap 3 (C-r2a): rho-gate -- CLOSED (both halves)

**Regularity half.** Under (P1) identity at zero raw parameters, (P2)
monotone endpoint-fixed profiles, (P3) joint C^{1,1} of the profile in
(theta, psi) -- all satisfied by the implemented gated RQS (with its
min_frac / dlog_max condition bounds) and by the Fourier profile -- the
gated layer T(u, s) = Phi(u, s/|s|, h(|s|) Theta(|s|)),
h = rho^2/(rho^2 + rho_0^2), extends across {s = 0} as a C^1 map with
DT(u,0) = (id, 0), and DT is Lipschitz: T is C^{1,1} on the whole
configuration space (Thm `thm:gc-gate`). Key bounds:
|T - id| = O(rho^2), ||dT/ds|| <= C rho (the O(rho^2) gate beats the
O(1/rho) pole derivative with one power to spare). The class is sharp both
ways:
- gate exponent 1 fails: for profiles containing the sin(2 theta) mode the
  ray derivatives at s = 0 are EVEN in the direction (q_2(omega) =
  2(u.omega)[(u.omega)u - omega]), so no derivative exists. (Subtlety: the
  pure sin(theta) mode alone happens to stay differentiable -- it is the
  linear spherical mode -- so a test using only that mode would falsely
  pass.)
- the rho^2 gate is not C^2: one-sided second differences along +-omega
  converge to (2/rho_0^2) Xi(+-omega) whose sin(theta)-component is odd;
  a C^2 map would give an even limit. So C^{1,1} exactly.
- any gate O(rho^{1+alpha}) gives C^{1,alpha}; even-in-rho rational gates
  (like the implemented one) are moreover real-analytic in s itself.

**"Is C^1 even required" half -- the gap partly dissolves, now with proof.**
Prop `prop:gc-cov`: on a compact Riemannian manifold, any bijection that is
locally bi-Lipschitz with its inverse satisfies the change-of-variables
identity with the a.e. Jacobian (Rademacher + Evans-Gariepy area formula;
also a piecewise version). Hence the generalized-work identity is exact for
any such layer: a.e. differentiability suffices; C^1 was never needed for
exactness. This proves the assertion used at E11 and covers convention (ii)
(hard cutoff at rho < eps_rho), including the implementation's rho_eps =
1e-12 guard (a jump of size O(1e-24), covered by the piecewise version).
What C^{1,1} buys instead: log J -> 0 like O(rho^2) at the stratum, so the
work stays bounded and continuous -- the property training and var(W) care
about. Numerics: measured scaling rho^2.000 / rho^0.999; O(1) linearity
violation for the exponent-1 gate; O(1) odd second-difference for the
exponent-2 gate.

## Gap 4 (A22): ergodicity of the embedded cluster -- CLOSED

**Framework used** (the assignment asked to name it): general-state-space
Markov chains; Doeblin minorization / small sets; the whole state space is
small, which is the strongest standard condition and implies
psi-irreducibility, aperiodicity, Harris recurrence, and uniform ergodicity
(Meyn-Tweedie, Ch. 16.2). No naive topological irreducibility is used.

**The two quantitative inputs**:
1. Reflected-spin kernel (Lem `lem:gc-reflect`): for r uniform on S^{n-1},
   the law of R_r u has density |u' - u|^{-(n-2)} (normalization exactly 1)
   w.r.t. the uniform measure, hence >= 2^{-(n-2)} everywhere (= 1/4 for
   SU(2) ~ S^3; exactly uniform for n = 2). This makes precise how drawing
   the direction uniformly at every step supplies mixing across directions.
2. Uniform singleton bound (Lem `lem:gc-singleton`): P(cluster = {seed}) >=
   exp(-2 betaJ Delta) uniformly in configuration AND direction (Delta =
   max degree; for the SU(2) PCM normalization substitute betaJ -> 2 beta).

**Theorem** (`thm:gc-minorization`): P^m(x, .) >= eps nu with m = |Lambda|,
nu = uniform product measure, eps = (delta 2^{-(n-2)} / |Lambda|)^m > 0,
for every starting configuration. With detailed balance
(cluster_obstruction.tex `prop:validity`), the Boltzmann measure is the
unique invariant law and ||P^k(x,.) - pi||_TV <= (1-eps)^{floor(k/m)}
uniformly in x (5-line coupling proof included; aperiodicity since
P^{m+j} >= eps nu for all j).

**Made precise, as requested**: for FIXED r the chain is maximally
reducible (each spin confined to a 2-point orbit; at most 2^V reachable
configurations) -- the uniform direction is not a convenience but the
sole source of irreducibility. Extensions: any seed law with mass >= q_min
works; composing with other pi-invariant kernels preserves everything.

**Honesty**: eps is astronomically small; this is a correctness statement
(no invariant sets, no periodicity, convergence from every state), NOT a
mixing-time bound. Efficiency of Wolff is a separate empirical matter.
Numerics: density formula vs MC on S^2/S^3/S^4 (400k samples, all bins in
sampling error, normalization 1.0000); singleton bound holds on random and
ordered configs; growth simulation matches the product formula.

## Gap 5 (A21): CP^{N-1} ladder entry -- CLOSED with a short proof

**Decision: a short self-contained proof exists**; it is five lines from
the Codazzi equation and is given as Thm `thm:gc-cpn`: if M is a totally
geodesic real hypersurface of CP^n (n >= 2, Fubini-Study) with unit normal
xi, then with V = J xi and D = {xi, V}^perp (J-invariant, dim 2n-2 >= 2),
Codazzi + the constant-holomorphic-curvature tensor (Kobayashi-Nomizu II,
Ch. IX, Prop. 7.3) force g(Y, JZ) = 0 for all Y, Z in D; taking Z = JY
gives -|Y|^2 = 0, contradiction. CP^1 = S^2 escapes (D = 0), matching the
O(3) ladder entry.

**Wiring into the ladder without classification machinery**: fixed sets of
involutive isometries are totally geodesic, and `thm:master`(b) of
cluster_obstruction.tex produces a codim-1 totally geodesic hypersurface
from any FK-compatible involution; the projector embedding z z^dag is
PSU(N)-equivariant and CP^{n} is isotropy irreducible, so the induced
metric is a multiple of Fubini-Study, and any embedding with the same Gram
action induces the same metric by polarization (Cor `cor:gc-ladder`).
Wigner's theorem / the CEPS classification of involutions is NOT needed for
the no-go; the CEPS citation stays as provenance (their result is stronger:
a full classification). No padding: half a page total.

## Gap 6 (A19): Hurwitz framing -- DECIDED (definite answer)

**Answer: (b), a corollary -- upgraded from analogy to exact equivalence --
plus a genuine independent second proof that is NOT Hurwitz.**
Thm `thm:gc-simple`: for compact connected simple G, TFAE:
(i) a totally geodesic hypersurface exists;
(ii) some hyperplane of g is a Lie triple system;
(iii) dim g = 3;
(iv) g ~ su(2);
(v) the bi-invariant metric has constant curvature;
(vi) a multiple of the bracket extends to a normed division algebra on
     R + g.
The new content is (ii) => (iii), the *ideal argument*: curvature
invariance of xi^perp forces [h, W] in R xi for W = im(ad_xi), making
R xi + W an ideal, hence = g by simplicity; then Jacobi on W with the
invertible skew map ad_xi kills dim W >= 3 (and dim W = 1 is impossible
for a skew invertible map), so dim g = 3. This is classification-free (no
root data, no Cartan machinery, no CEPS appendix) and strictly extends
`lem:LTS` of cluster_obstruction.tex from su(N) to every compact simple
algebra (new corollary: the no-go also covers e.g. Spin(5) or G_2 chiral
models).

**Where Hurwitz actually sits**: only in (vi) <=> (iv). Direction (vi) =>
(iv): normed division algebras are alternative; the Jacobiator of the
commutator equals 6x the associator in an alternative algebra; Jacobi kills
the associator, so the algebra is associative, and Frobenius leaves R, C,
H -- i.e. su(2). The octonions are exactly the case excluded by Jacobi,
which is why S^7 is not a group. So: Hurwitz supplies no independent proof
of the obstruction (all exclusion power is in Codazzi + the ideal/Jacobi
step, or, in the algebraic route of cluster_obstruction.tex, in the span
linearization -- whose N = 2 escape, quaternionic Cayley-Hamilton, is the
composition law of H, i.e. the same coin as (vi)). And the division-algebra
list has no independent exclusion power: every sphere S^{n-1} admits Wolff
regardless of division structure (not necessary), and S^7 has division
structure but is not a group (not sufficient).

**Recommendation for the manuscript**: keep one remark stating the
equivalence (i)-(vi); present the ideal/Jacobi argument (or, for SU(N)
only, the existing root computation) as the proof; delete any phrasing that
suggests Hurwitz *proves* the no-go. Ledger row A19 can close as DECIDED.

Numeric face of the ideal argument: min over xi != 0 of rank(ad_xi) is 2 on
su(2) and 2(N-1) >= 4 on su(3), su(4) (checked): only su(2) admits the
2-dimensional image the hyperplane forces.

## Honest caveats (nothing left open in the six rows, but for the record)

1. Gap 3's theorem is conditional on (P1)-(P3); these are verified for the
   implemented spline family *with its built-in condition-number bounds*
   (min_frac, dlog_max). A future conditioner with unbounded raw outputs
   would degrade the uniform C^{1,1} constants (pointwise C^1 survives on
   compact parameter ranges, which training always provides in practice).
2. Gap 4 proves correctness (unique invariant measure, convergence from
   every state), not efficiency; the Doeblin constant is e^{-c V}. Any
   mixing-time claim would be a new, open problem -- deliberately not made.
3. Gap 1/2 theorems assume nothing beyond d_i > 0 resp. the SVD; no gap.
4. The numerical checks for N = 4..7 corroborate theorems proved for all
   N; they are labeled evidence, not proof, in both the tex and here.
5. References: Meyn-Tweedie 2009 (Ch. 16), Evans-Gariepy 2015 (Ch. 3),
   Kobayashi-Nomizu Vol. II 1969 (Ch. IX), Hurwitz 1898, Baez 2002 were
   verified against the published record on 2026-08-13 (web search:
   publisher pages / MathSciNet / journal data). Keys reused from the
   already-verified bibliographies: CEPS1993, Kabsch1976, Umeyama1991.
   BibTeX for the new keys is in a comment block at the end of
   gap_closure.tex.
