# Priority check for A19: reflection hypersurfaces in compact simple groups

Date: 2026-08-13.  Task: decide whether Theorem `thm:gc-simple` of
`theory/gap_closure.tex` -- "a compact connected simple Lie group with a
bi-invariant metric admits a totally geodesic hypersurface iff dim g = 3
(iff g = su(2)), proved by a new ideal/Jacobi argument that generalizes
the su(N) computation of cluster_obstruction.tex to every compact simple
group" -- is (a) already in Caracciolo-Edwards-Pelissetto-Sokal (CEPS),
Nucl. Phys. B 403 (1993) 475, (b) classical in the differential-geometry
literature, or (c) genuinely new.  This closes ledger rows A19 (the
priority half) and H2.

New file; no existing file modified.  Encoding: pure ASCII (valid UTF-8,
no null bytes).  All quotations below were checked against the actual
sources named, not against titles or abstracts alone; the two access
limitations are declared in Section 8.

## 0. Verdict in one line

**(b), and in the relevant sense also (a): the statement is classical --
Iwahori (1966) for the involutive-isometry ("mirror") form, Chen-Nagano
(1978) for the totally-geodesic-hypersurface form, Onishchik (1980) and
Berndt-Olmos (2018) for the index form, Leung (1974/1979) by
classification -- and CEPS themselves state the general theorem for all
irreducible Riemannian symmetric spaces (which includes every compact
simple Lie group) as their Theorem 3.3, with attribution to Iwahori.
Nothing about the generalization from SU(N) to arbitrary compact simple
G is new.  The ideal/Jacobi *proof* is correct and pleasantly short, but
the same core mechanism (the hyperplane's normal generates an ideal)
already appears in Tsukada's 1996 proof of the naturally-reductive
generalization, so it must be presented, at most, as a self-contained
elementary proof of a classical theorem -- never as a new result.**

## 1. The claim under check, precisely

Theorem `thm:gc-simple` (gap_closure.tex, Sec. "Gap A19"): for a compact
connected simple Lie group G with bi-invariant metric, Lie algebra g,
the following are equivalent:

  (i)   some (equivalently every) point of G lies on a totally geodesic
        hypersurface (codimension-one totally geodesic submanifold,
        possibly only locally);
  (ii)  some hyperplane h of g is a Lie triple system,
        [[h,h],h] <= h;
  (iii) dim g = 3;
  (iv)  g = su(2)  (G = SU(2) or SO(3));
  (v)   the bi-invariant metric has constant sectional curvature;
  (vi)  a multiple of the bracket extends to a normed division algebra
        on R + g.

The equivalent involution form (used by the physics): no isometric
involution of G has a fixed component of codimension one -- equivalently
no involutive isometry whose differential at a fixed point has
one-dimensional (-1)-eigenspace -- unless g = su(2).  The physics
consequence (Corollary `cor:gc-lts` + `thm:master`(b) of
cluster_obstruction.tex): no FK-compatible Wolff-type embedded-cluster
update exists for any compact simple group target other than SU(2),
SO(3) -- e.g. also Spin(5) or G_2 principal chiral models.

The novelty claim being audited: gap_closure.tex calls the step
(ii)=>(iii) "the ideal argument; new" and describes the theorem as "an
independent classification-free second proof ... which extends the
su(N) root-space computation ... to every compact simple group";
LOOP_LEDGER.md row H2 asks whether "a statement covering all compact
simple groups would be a genuine extension rather than a re-derivation".

## 2. Verification of the proof (it is correct)

I checked every step of `thm:gc-simple` by hand.

(i)=>(ii).  Left translation moves the hypersurface to the identity
(translations are isometries; this also gives "some iff every point" by
homogeneity).  Total geodesy means vanishing second fundamental form
near the point; the Codazzi equation then gives R(X,Y)Z in T_eF for all
X,Y,Z in the tangent hyperplane h; with R(X,Y)Z = -(1/4)[[X,Y],Z]
(bi-invariant metric; cluster_obstruction.tex `lem:geometry`) this is
exactly the Lie-triple condition.  Correct, local, and independent of
pi_1(G).

(ii)=>(iii), the ideal/Jacobi argument.  Fix an ad-invariant inner
product (exists by compactness; unique up to scale on simple g, and the
LTS condition does not depend on it).  Write h = xi-perp.

- LTS <=> <[[X,Y],Z], xi> = 0 <=> <[X,Y],[Z,xi]> = 0 for X,Y,Z in h,
  i.e. [h,h] perp W with W := [h,xi] = im(ad_xi)  (ad_xi xi = 0).  OK.
- W perp xi (invariance), so W <= h.  OK.
- [h,W] <= R xi:  <[Y,w],X> = -<[Y,X],w> = 0 for X,Y in h, w in W,
  since [Y,X] in [h,h] perp W.  OK.
- [xi,W] <= im(ad_xi) = W.  OK.
- Hence R xi + W is an ideal; it is nonzero (W = 0 would make xi
  central in a simple algebra), so by simplicity g = R xi + W and
  h = W (dimension count, W <= h).  OK.
- [W,W] <= [h,W] <= R xi; write [w1,w2] = omega(w1,w2) xi.  The map
  A = ad_xi|_W is skew and invertible on W: ker(ad_xi) =
  (im ad_xi)-perp = W-perp = R xi for a skew operator, and
  R xi cap W = 0.  OK.
- Jacobi on w1,w2,w3 in W gives omega(w1,w2) A w3 + cyclic = 0; apply
  A^{-1}; if dim W >= 3 evaluate on independent triples to get
  omega == 0, whence [g,g] = [xi,W] <= W, a proper subspace,
  contradicting perfectness of a simple algebra.  dim W = 1 is
  impossible for an invertible skew map.  Hence dim W = 2,
  dim g = 3.  OK.

(iii)=>(iv): on a 3-dimensional g the invariant volume form makes
<[X,Y],Z> alternating, so [X,Y] = kappa X x Y in an oriented
orthonormal basis; kappa != 0 (simple), so g = su(2).  OK (compactness
enters through positive-definiteness of the invariant product, which
excludes sl(2,R)).

(iv)=>(v), (v)=>(ii), (iv)=>(i), (iv)<=>(vi): routine and correct as
written; (vi)=>(iv) via alternativity + the Jacobiator = 6 x associator
identity + Frobenius is also correct.

No error found.  The equivalence chain closes without ever invoking
Cartan's existence theorem for totally geodesic submanifolds (the
existence direction (iv)=>(i) is explicit great 2-spheres), so the
proof is genuinely self-contained.  The numerical sanity check in
theory/gap_checks (min over xi != 0 of rank(ad_xi) = 2 on su(2),
2(N-1) >= 4 on su(3), su(4)) is consistent with the mechanism (the
hyperplane forces im(ad_xi) = xi-perp, i.e. rank dim(g)-1, which for
su(N>=3) no xi achieves).

So the question is purely one of priority, and the answer is that the
statement is classical several times over.

## 3. The involution ("mirror") form is already in CEPS, via Iwahori 1966

I downloaded and read the LaTeX source of CEPS, arXiv:hep-lat/9205005
(= Nucl. Phys. B 403 (1993) 475).  The relevant content:

- Abstract (verbatim): "Such an isometry exists only if the manifold is
  a discrete quotient of a product of spheres."  This is already the
  fully general statement of the criterion, for arbitrary target
  manifolds in their class -- not just SU(N) and CP^{N-1}.

- Sec. 3.2 "General Theory": "The irreducible Riemannian symmetric
  spaces admitting a mirror have been completely classified by Iwahori
  [Iwahori_66]:" followed by

    THEOREM 3.3.  Let M be an irreducible Riemannian symmetric space of
    dimension n.  Then the following are equivalent:
    (a) M admits an involutive isometry whose fixed-point manifold has
        at least one connected component of codimension 1.
    (b) M is a space of constant curvature.
    (c) M is isometric to either the sphere S^n, the real projective
        space RP^n, or the hyperbolic space H^n.

  with the note "[Here (b) <=> (c) follows from Corollary 3.2, and
  (c) => (a) is easy.  The hard part of the proof is (a) => (b).]".
  A compact connected simple Lie group with bi-invariant metric IS an
  irreducible Riemannian symmetric space (of compact type, type II:
  G = (GxG)/Delta G; the isotropy representation is Ad, irreducible
  exactly because g is simple).  SU(2) = S^3 and SO(3) = RP^3 are the
  only constant-curvature compact simple group manifolds.  Hence
  Theorem 3.3 *contains* the general compact-simple-group statement,
  and CEPS state it and use it.

- Appendix A, Corollary A.12: for an irreducible compact Riemannian
  symmetric target, non-frustration of the embedded Ising model forces
  M isometric to S^n with T the codimension-1 reflection.  This is the
  algorithmic no-go drawn for EVERY irreducible compact symmetric
  target at once -- all compact simple groups included, hence also
  Spin(5) and G_2 chiral models.  The extension promised by
  Corollary `cor:gc-lts` is therefore already available in CEPS by
  citation.

- Appendix B ("Involutive Isometries of SU(N)") is SU(N)-specific: its
  Theorems B.1-B.5 classify the isometries (via Cartan 1927 / Wolf
  1962), the involutive ones, their conjugacy classes and fixed-point
  manifolds with codimensions, concluding (Sec. 3.1, Example 5): "in
  SU(N), N >= 3, there do not exist involutive isometries of
  codimension 1 (or even codimension 2)."  Smallest codimensions found:
  3 for SU(3) (A -> A^T), 5 for SU(4) (A -> -J Abar J), 2N-2 for
  SU(N>=5) (A -> I_1 A I_1).  A footnote there says "See also
  [Leung_74, Theorem 3.3] for an alternate derivation of this list,
  based on a Lie-algebraic analysis."  So the answer to "does CEPS
  Appendix B already state the general compact-group case?" is: no,
  Appendix B itself is SU(N) only -- but the general case is in the
  main text (Theorem 3.3 + Corollary A.12), quoted from Iwahori.

- CEPS Sec. 3.2, Remark 2 also cites Onishchik 1980 (and Sabinin 1970)
  as related work "we have not yet been able to obtain".

- Appendix A, Further Remark 3: "Wolf [Wolf_63] has shown much more: in
  CP^{N-1} (N >= 3) there are no closed totally geodesic submanifolds
  of codimension 1.  Moreover, the same holds for quaternionic
  projective space QP^{N-1}.  In fact, Wolf [Theorem 1]{Wolf_63}
  obtains a complete list of the totally geodesic submanifolds of
  S^{N-1}, RP^{N-1}, CP^{N-1}, QP^{N-1} and CayleyP^2."  (Relevant
  context for the A21 row: the totally-geodesic form for CP^{n} is also
  classical, Wolf 1963.)

CEPS bibliography entries (as printed there): Iwahori_66 = N. Iwahori,
in Proceedings of the United States-Japan Seminar on Differential
Geometry (Tokyo, Nippon Hyoronsha, 1966), pp. 57-62;  Leung_74 =
D.S.P. Leung, Indiana Univ. Math. J. 24, 327 (1974); 24, 1199 (E)
(1975);  Chen_77 = B.-Y. Chen and T. Nagano, Duke Math. J. 44, 745
(1977);  Wolf_63 = J.A. Wolf, Illinois J. Math. 7, 447 (1963);
Oniscik_80 = A.L. Oniscik, in Geometric Methods in Problems of Algebra
and Analysis, no. 2 (Yaroslavl, 1980) [Russian];  Cartan_27 = E.
Cartan, Ann. Mat. Pura Appl. 4, 209 (1927).

## 4. The totally-geodesic-hypersurface form is classical

Beyond the mirror form, the exact statement (i)<=>(v) of
`thm:gc-simple` -- with "totally geodesic hypersurface", no involution
mentioned -- is a special case of each of the following, all verified
as described:

1. **Iwahori 1966.**  N. Iwahori, "On discrete reflection groups on
   symmetric Riemannian manifolds", Proc. U.S.-Japan Seminar in
   Differential Geometry (Kyoto, 1965), Nippon Hyoronsha, Tokyo, 1966,
   pp. 57-62.  MR0217741 (36 #830).  Statement as quoted by CEPS
   Theorem 3.3 above (their attribution: "completely classified by
   Iwahori"); independently, Alekseevsky-Kriegl-Losik-Michor,
   "Reflection groups on Riemannian manifolds", Ann. Mat. Pura Appl.
   186 (2007) (arXiv:math/0306078), describe it as: an irreducible
   Riemannian symmetric space of compact type admitting an involutive
   isometry whose fixed set has a codimension-one component is a sphere
   or real projective space, and note the noncompact analogue was
   proved separately.  Berndt-Olmos (item 5 below) write: "For i(M)=1
   and i(M)=2 we provide alternative proofs of the classifications by
   Iwahori and Onishchik, respectively."  Note the mirror form covers
   the hypersurface form at codimension one: a hyperplane Lie triple
   system is automatically *reflective*, because its orthogonal
   complement is a line and any line is trivially a Lie triple system
   ([[Rxi,Rxi],Rxi] = 0); so codimension-one totally geodesic and
   codimension-one reflective coincide, and the mirror classification
   settles both.  (Reflective = component of the fixed set of an
   involutive isometry; reflective LTS = LTS whose orthocomplement is
   an LTS: see e.g. Berndt-Olmos-Rodriguez-Vasquez, "The index
   conjecture for symmetric spaces", arXiv:2003.01393, Introduction.)

2. **Chen-Nagano 1978.**  B.-Y. Chen and T. Nagano, "Totally geodesic
   submanifolds of symmetric spaces, II", Duke Math. J. 45 (1978)
   405-425.  The statement "a simply connected irreducible Riemannian
   symmetric space admits a totally geodesic hypersurface iff it has
   constant sectional curvature" is attributed to this paper by:
   (a) Tsukada 1996 (item 6), whose published proof says verbatim "If
   Lambda_m = 0, then M is a simply connected irreducible Riemannian
   symmetric space.  In this case, our theorem has been proved by B.Y.
   Chen and T. Nagano [1]" ([1] = part II, the (M+,M-) paper);
   (b) the zbMATH review of Tsukada's paper (Zbl 0871.53042, via the
   MaRDI portal): "B.-Y. Chen and T. Nagano proved that a simply
   connected, irreducible symmetric space has constant sectional
   curvature if and only if it admits a totally geodesic hypersurface";
   (c) Erjavec-Inoguchi, "Codazzi hypersurfaces..." (Glasgow Math. J.,
   2025 preprint, Hokkaido repository), ref. [8] = part II: "Chen and
   Nagano [8] proved that a simply connected, irreducible symmetric
   space admits a totally geodesic hypersurface if and only if it is of
   constant curvature";
   (d) the survey Inoguchi(-et al.), Fundam. J. Math. Appl. (dergipark,
   2024), same attribution.
   I could not access the Duke paper itself, so the theorem number
   inside part II is not pinned down here; the attribution rests on the
   four independent published statements above, one of them by an
   author of a direct generalization.  B.-Y. Chen's own strengthening,
   "Classification of totally umbilical submanifolds in symmetric
   spaces", J. Austral. Math. Soc. Ser. A 30 (1980) 129-136, Theorem 1
   ("If an irreducible symmetric space M admits a totally umbilical
   hypersurface N, then both M and N are of constant curvature") drops
   simple connectivity and contains the totally geodesic case.  This is
   also the sharp answer to the "isoparametric" line of the search
   brief: the natural strengthening in that direction (constant
   principal curvatures, umbilical case) is Chen 1980; the totally
   geodesic statement needed by the manuscript does not come from the
   isoparametric literature proper.

3. **Onishchik 1980.**  A.L. Onishchik, "Totally geodesic submanifolds
   of symmetric spaces" [O vpolne geodezicheskikh podmnogoobraziyakh
   simmetricheskikh prostranstv], in: Geometric Methods in Problems of
   Algebra and Analysis, No. 2, Yaroslavl State Univ., Yaroslavl, 1980,
   pp. 64-85 (Russian).  Introduced the index i(M) = minimal
   codimension of a proper totally geodesic submanifold and classified
   the irreducible simply connected symmetric spaces with i(M) <= 2; in
   particular i(M) = 1 iff M has constant curvature.  Verified via
   Berndt-Olmos, arXiv:1405.0598 (J. Diff. Geom. 104 (2016) 187-217),
   Introduction: "This notion was introduced by Onishchik in [13] who
   also classified the irreducible simply connected Riemannian
   symmetric spaces M with i(M) <= 2", with [13] = the full Russian
   citation above.  (CEPS cite the same paper as related work they
   could not obtain.)

4. **Leung 1974/1979.**  D.S.P. Leung, "On the classification of
   reflective submanifolds of Riemannian symmetric spaces", Indiana
   Univ. Math. J. 24 (1974) 327-339; Errata ibid. 24 (1975) 1199;
   "Reflective submanifolds. III. Congruency of isometric reflective
   submanifolds and corrigenda to the classification of reflective
   submanifolds", J. Diff. Geom. 14 (1979) 167-177.  Classified the
   reflective submanifolds of irreducible symmetric spaces of compact
   type, with explicit tables (confirmed by S. Klein, "Totally geodesic
   submanifolds in Riemannian symmetric spaces", arXiv:0810.4413, and
   by Berndt-Olmos-Rodriguez-Vasquez, arXiv:2003.01393: "Reflective
   submanifolds of irreducible Riemannian symmetric spaces of compact
   type were studied by Leung in [15] and [16], where one can also find
   explicit tables concerning their classification").  Since
   codimension-one totally geodesic = codimension-one reflective (item
   1), Leung's tables settle the question for every compact simple
   group; CEPS's footnote confirms Leung's Theorem 3.3 already yields
   their SU(N) list.  (Related: T. Nagano (and M.S. Tanaka), "The
   involutions of compact symmetric spaces" I-V, Tokyo J. Math. 11
   (1988) 57-79; 15 (1992) 39-82; 18 (1995) 193-212; 22 (1999)
   193-211; 23 (2000) 403-416 -- the modern determination of all
   involutions and their fixed sets.)

5. **Berndt-Olmos 2018.**  J. Berndt and C. Olmos, "On the index of
   symmetric spaces", J. Reine Angew. Math. (Crelle) 737 (2018) 33-48
   (arXiv:1401.3585).  Proves rk(M) <= i(M) for every irreducible
   Riemannian symmetric space, gives "alternative proofs of the
   classifications by Iwahori and Onishchik" for i(M) = 1 and 2
   (their own wording), and records that i(M) is unchanged under
   Riemannian coverings, which disposes of the non-simply-connected
   case (SO(N), PSU(N), ...) cleanly.  For a compact simple group,
   rank as a symmetric space = rank of g, so rk >= 2 alone kills
   hypersurfaces for every G with rk(g) >= 2, and the rank-one cases
   su(2) are the constant-curvature ones.  (Their index values match
   CEPS Appendix B: e.g. smallest fixed-set codimension 2N-2 in
   SU(N>=5).)

6. **Tsukada 1996 (naturally reductive generalization).**  K. Tsukada,
   "Totally geodesic hypersurfaces of naturally reductive homogeneous
   spaces", Osaka J. Math. 33 (1996) 697-707.  Main Theorem (verbatim
   from the journal PDF): "If a simply connected irreducible (as a
   Riemannian manifold) naturally reductive homogeneous space M admits
   a totally geodesic hypersurface, then M has constant sectional
   curvature."  Bi-invariant metrics on compact groups are symmetric,
   hence naturally reductive; this paper therefore also contains the
   claim, for a strictly larger class of metrics.  Earlier partial
   results: K. Tojo, Tsukuba J. Math. 20 (1996) 181-190 (dimensions
   3,4,5) and J. Math. Soc. Japan 49 (1997) 781-815 (normal homogeneous
   spaces).  Later homogeneous classification: Y. Nikolayevsky,
   "Totally geodesic hypersurfaces of homogeneous spaces", Israel J.
   Math. 207 (2015) 361-375 (a simply connected homogeneous space with
   a totally geodesic hypersurface is a product with a constant-
   curvature factor, or a specific warped/twisted product).  CEPS's
   1993 Remark ("open question whether (a) => (b) holds for irreducible
   homogeneous non-symmetric M") was thus answered affirmatively for
   naturally reductive spaces by Tsukada.

7. **Rank-one spaces / Wolf 1963.**  J.A. Wolf, "Elliptic spaces in
   Grassmann manifolds", Illinois J. Math. 7 (1963) 447-462 (with the
   companion "Geodesic spheres in Grassmann manifolds", ibid. 425-446):
   complete list of totally geodesic submanifolds of S^n, RP^n, CP^n,
   QP^n, CayP^2.  Cited by CEPS for the stronger CP/QP statements; the
   natural citation for the A21 row alongside CEPS.

Important scope caveat that the manuscript should preserve: WITHOUT
irreducibility the folklore statement "totally geodesic hypersurface =>
constant curvature" is FALSE -- S^n x E^1 and H^n x E^1 are symmetric
and have totally geodesic hypersurfaces (explicitly noted by
Erjavec-Inoguchi; also visible from Nikolayevsky's classification).
Cartan's "axiom of planes" theorem (constant curvature from totally
geodesic hypersurfaces through every point tangent to every hyperplane,
Lecons sur la geometrie des espaces de Riemann) is the classical
non-homogeneous ancestor, but I did not verify it against Cartan's text
and it is not needed: the correct anchors are items 1-6.  For the books
in the search brief: Helgason (1978), Ch. IV Sec. 7, and
Kobayashi-Nomizu vol. II, Ch. XI (Theorem 4.3), contain the totally
geodesic <-> Lie triple correspondence but NOT the hypersurface
theorem; Wolf's "Spaces of Constant Curvature" supplies the
classification of constant-curvature space forms used in the
(b) <=> (c) step of CEPS Theorem 3.3 (their proof cites Wolf's Theorem
2.7.1, Corollary 2.7.2, Theorem 8.3.12), but not the mirror theorem
itself.

## 5. Is the ideal/Jacobi *proof* new?

Probably not in substance, and it must not be claimed as such.
Tsukada's published proof of the naturally reductive case proceeds by
taking the hyperplane V = xi-perp, forming from xi an invariant
subspace V_1, observing skewness (<phi_xi x, xi> = -<x, phi_xi xi> = 0),
setting O_1 = R xi + V_1 and deriving that the relevant subspaces "are
ideals of" the transvection algebra, then finishing by irreducibility
-- i.e. the same core move ("the normal direction generates an ideal")
that powers `thm:gc-simple`(ii)=>(iii), in a more general setting.  The
gap_closure endgame (Jacobi identity on W with the invertible skew map
ad_xi, killing dim W >= 3 via perfectness) is a compact specialization
to bi-invariant metrics that I did not find verbatim anywhere, and the
original proofs I could not inspect (Iwahori's proceedings, Onishchik's
Russian volume) may or may not contain it; Berndt-Olmos's alternative
proof is different (transversal maximal flats).  Honest assessment: the
half-page argument is a clean, fully self-contained proof of a
classical theorem in the special case needed here, of the same flavor
as arguments already in print.  It is worth keeping as an appendix
*with the classical attributions attached*, on the same footing as the
five-line Codazzi proof for CP^n (A21): pedagogical self-containment,
zero priority.

## 6. Physics follow-on literature

The general criterion is restated in the lattice literature after CEPS,
e.g. T. Mendes, A. Pelissetto and A.D. Sokal, "Multi-grid Monte Carlo
via XY embedding. General theory and two-dimensional O(N)-symmetric
non-linear sigma-models", Nucl. Phys. B (published Oct. 1996;
doi:10.1016/0550-3213(96)00376-8; commonly cited as B477, 203): "the
success of generalized Wolff-type embedding algorithms appears to be
limited to N-vector models (and possibly also RP^{N-1} models) [29]"
with [29] = CEPS.  The earlier proceedings version of CEPS is
S. Caracciolo, R.G. Edwards, A. Pelissetto and A.D. Sokal, Nucl. Phys.
B (Proc. Suppl.) 20 (1991) 72.  No later physics paper claiming the
compact-group generalization as new was found; the community treats it
as CEPS/Iwahori.

## 7. What this means for the manuscript and the ledger

1. `thm:gc-simple` stays correct, but every wording that presents the
   compact-simple-group statement as new must go.  Recommended framing:
   "The following equivalence is classical: the mirror form is due to
   Iwahori [Iwahori1966] (see also CEPS Theorem 3.3), the totally
   geodesic form to Chen and Nagano [ChenNagano1978] and Onishchik
   [Onishchik1980] (see Berndt-Olmos [BerndtOlmos2018] for a modern
   proof and the rank bound rk <= i); Leung's classification of
   reflective submanifolds [Leung1974] contains the list of all
   mirrors.  We give a short self-contained proof for the bi-invariant
   group case; the argument is in the spirit of Tsukada's proof of the
   naturally reductive generalization [Tsukada1996]."
2. Corollary `cor:gc-lts`'s physics extension (Spin(5), G_2, ...) is
   already available by citing CEPS Theorem 3.3 + Corollary A.12; cite,
   do not claim.
3. Ledger row A19: the *decision* (Hurwitz is an endpoint equivalence,
   not a proof route) stands; the "independent second proof, new,
   strictly more general" phrasing must be downgraded as above.
4. Ledger row H2: CLOSE as "NOT an extension -- classical (Iwahori
   1966; Chen-Nagano 1978; Onishchik 1980; Leung 1974; Tsukada 1996;
   Berndt-Olmos 2018) and contained in CEPS Sec. 3.2 by citation.
   Priority trap avoided."
5. cluster_obstruction.tex `rem:classical` already cites Chen-Nagano
   1978, Tsukada 1996, Iwahori 1966 for exactly this statement -- the
   gap-closure text should simply be brought in line with its own
   sibling file.  One refinement to `rem:classical` itself: the
   attribution there ("Chen-Nagano [ChenNagano1978]; extended ... by
   Tsukada") is correct, and the mirror version is Iwahori's; add
   Onishchik/Berndt-Olmos if a modern citation is wanted.

Suggested BibTeX (new keys; Leung1974, ChenNagano1978, Iwahori1966,
Tsukada1996 already exist in cluster_obstruction.tex's bibliography):

    @incollection{Onishchik1980,
      author    = {Oni{\v s}{\v c}ik, A. L.},
      title     = {Totally geodesic submanifolds of symmetric spaces},
      booktitle = {Geometric Methods in Problems of Algebra and
                   Analysis, No.~2},
      pages     = {64--85},
      publisher = {Yaroslavl State University},
      address   = {Yaroslavl},
      year      = {1980},
      note      = {In Russian}
    }
    @article{BerndtOlmos2018,
      author  = {Berndt, J{\"u}rgen and Olmos, Carlos},
      title   = {On the index of symmetric spaces},
      journal = {J. Reine Angew. Math.},
      volume  = {737},
      pages   = {33--48},
      year    = {2018},
      doi     = {10.1515/crelle-2015-0060}
    }
    @article{Wolf1963,
      author  = {Wolf, Joseph A.},
      title   = {Elliptic spaces in {G}rassmann manifolds},
      journal = {Illinois J. Math.},
      volume  = {7},
      pages   = {447--462},
      year    = {1963}
    }
    @article{Chen1980umbilical,
      author  = {Chen, Bang-Yen},
      title   = {Classification of totally umbilical submanifolds in
                 symmetric spaces},
      journal = {J. Austral. Math. Soc. Ser. A},
      volume  = {30},
      pages   = {129--136},
      year    = {1980}
    }

## 8. Search log, access record, and what could not be verified

Method: read gap_closure.tex / gap_closure_notes.md /
cluster_obstruction.tex / LOOP_LEDGER.md (rows A19, H2); verified the
proof by hand; downloaded and read the CEPS LaTeX source
(arXiv:hep-lat/9205005, e-print tarball, file 9205005.tex, 115976 bytes
gzipped) -- all CEPS quotations above are from that source, with
grep-verified line context; web searches (2026-08-13) on: Chen-Nagano
I/II contents; Onishchik index; Berndt-Olmos index papers
(arXiv:1401.3585, 1405.0598, 2003.01393 full texts read in relevant
part); Iwahori 1966 bibliographic record (MR0217741) and statements of
his theorem in Alekseevsky-Kriegl-Losik-Michor (arXiv:math/0306078);
Leung's classification (via Klein's survey arXiv:0810.4413 and
arXiv:2003.01393, both quoting the tables); Tsukada 1996 (journal PDF
text via the Osaka University repository, Main Theorem and proof
fragments read verbatim); Tojo 1996/1997 and Nikolayevsky 2015 (via the
2024 dergipark survey and the Tsukuba journal page); Wolf 1963
(Illinois J. Math. landing page, content confirmed); CEPS follow-on
physics (Mendes-Pelissetto-Sokal 1996).  Searches for "codimension one
Lie triple system" and neighboring phrases surfaced no verbatim
occurrence of the ideal/Jacobi argument for the group case.

Not accessible / not fully verified, stated plainly:

- Iwahori 1966: proceedings text not available online; statement
  verified only through CEPS Theorem 3.3, the MR number, Berndt-Olmos's
  attribution, and Alekseevsky et al.'s description.  His proof could
  not be compared with the ideal/Jacobi argument.
- Chen-Nagano 1978 (Duke): paywalled; the hypersurface theorem's number
  inside the paper is unknown to me.  Attribution verified through four
  independent published sources (Sec. 4, item 2), including Tsukada's
  in-proof citation.
- Onishchik 1980: Russian original not available; content taken from
  Berndt-Olmos's precise description (they re-prove it).
- Leung 1974: Indiana paywall; content taken from CEPS's footnote and
  two independent surveys quoting the tables.
- Sabinin 1970 (cited by CEPS as related): not accessed at all.
- Mendes-Pelissetto-Sokal: journal volume/pages (B477, 203) not
  re-verified against the publisher record, only the DOI landing page
  (journal + Oct. 1996) -- flagged accordingly in Sec. 6.
- zbMATH direct queries timed out twice; zbMATH review content was
  obtained through the MaRDI portal mirror instead.

None of these gaps affects the verdict: the CEPS source alone (Theorem
3.3 + Corollary A.12), which I read in full, already contains the
general compact-simple-group statement with attribution to Iwahori.

## 9. Verdict (full form)

The statement of `thm:gc-simple` -- in both its totally-geodesic and
its involutive-isometry forms, for every compact simple Lie group and
indeed for every irreducible Riemannian symmetric space -- is classical
mathematics with at least five independent published anchors (Iwahori
1966; Chen-Nagano 1978; Onishchik 1980; Leung 1974; Tsukada 1996; plus
the modern Berndt-Olmos 2018), and the physics-relevant general form
is stated, attributed and exploited in CEPS 1993 itself (Theorem 3.3,
Corollary A.12).  The ideal/Jacobi proof is correct and may be kept as
a self-contained appendix argument with full attribution; it carries no
priority.  The manuscript must cite, not claim.  This is exactly the
trap the ledger feared at H2, caught before reaching a manuscript.
