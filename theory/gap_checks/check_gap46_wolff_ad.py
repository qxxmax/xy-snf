# check_gap46_wolff_ad.py -- numerical sanity checks for gap_closure.tex,
# Gaps 4 and 6.
#
# Gap 4 (A22): (i) the law of the reflected spin R_r u, r uniform on S^{n-1},
# has density |u' - u|^{-(n-2)} * (normalization 1) with respect to the uniform
# measure on S^{n-1} -- in particular bounded below by 2^{-(n-2)}; (ii) the
# single-site-cluster probability of the O(4) Wolff update is bounded below by
# exp(-2*betaJ*degree), uniformly in the configuration and in r; a direct
# cluster-growth simulation matches the product formula.
#
# Gap 6 (A19): min over nonzero xi of rank(ad_xi) on su(N) is 2 for N=2 and
# 2(N-1) >= 4 for N>=3 (the codimension-2-centralizer step of the ideal
# argument: only su(2) admits im(ad_xi) of dimension 2).
#
# CPU only, float64, numpy only.  Evidence, not proof.

import numpy as np

rng = np.random.default_rng(11)
PI = np.pi
FAIL = []


def note(ok, msg):
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {msg}")
    if not ok:
        FAIL.append(msg)


# --------------------------------------------------------------------------
# Gap 4 (i): reflected-spin density on S^{n-1}
# --------------------------------------------------------------------------

print("== Gap 4: reflected-spin kernel density ==")
M = 400_000
for n in (3, 4, 5):
    r = rng.normal(size=(M, n))
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    s = np.zeros(n)
    s[0] = 1.0
    t = r[:, 0]                                   # r . s
    sp = s[None, :] - 2.0 * t[:, None] * r        # reflected spin
    c = np.clip(sp[:, 0], -1.0, 1.0)              # cos(theta')
    # predicted density w.r.t. the uniform probability measure on S^{n-1}:
    # f(theta') = (2 sin(theta'/2))^-(n-2); bin in theta' and compare masses.
    nb = 30
    edges = np.linspace(0.0, PI, nb + 1)
    th = np.arccos(c)
    counts, _ = np.histogram(th, bins=edges)
    # uniform measure of each bin and predicted mass, by fine quadrature
    tt = np.linspace(1e-9, PI, 20001)
    w_unif = np.sin(tt) ** (n - 2)
    w_unif /= np.trapezoid(w_unif, tt)
    f_pred = (2.0 * np.sin(tt / 2.0)) ** (-(n - 2.0))
    mass_pred = np.array([np.trapezoid(np.where((tt >= a) & (tt < b),
                                                w_unif * f_pred, 0.0), tt)
                          for a, b in zip(edges[:-1], edges[1:])])
    mass_emp = counts / M
    sel = mass_pred > 2e-3                        # well-populated bins
    rel = np.abs(mass_emp[sel] - mass_pred[sel]) / mass_pred[sel]
    sampling = 4.0 / np.sqrt(np.maximum(counts[sel], 1.0))   # ~4 sigma
    ok = bool(np.all(rel < np.maximum(sampling, 0.02)))
    note(ok, f"S^{n-1}: empirical bin masses match density |u'-u|^-({n-2}) "
             f"(max rel err {rel.max():.3f}, predicted total {mass_pred.sum():.4f})")
    # lower bound 2^-(n-2): the last bins (theta' near pi) have the least density
    dens_last = mass_emp[-1] / np.trapezoid(np.where(tt >= edges[-2], w_unif, 0.0), tt)
    note(dens_last > 2.0 ** (-(n - 2)) * 0.9,
         f"S^{n-1}: min density {dens_last:.4f} >~ 2^-(n-2) = {2.0**(-(n-2)):.4f}")

# --------------------------------------------------------------------------
# Gap 4 (ii): singleton-cluster bound for O(4) Wolff on a 4x4 torus
# --------------------------------------------------------------------------

print("== Gap 4: singleton-cluster lower bound (O(4), 4x4 torus) ==")
L, betaJ = 4, 1.0
DEG = 4                                            # 2d torus degree


def random_config():
    u = rng.normal(size=(L, L, 4))
    return u / np.linalg.norm(u, axis=-1, keepdims=True)


def neighbours(x, y):
    return [((x + 1) % L, y), ((x - 1) % L, y), (x, (y + 1) % L), (x, (y - 1) % L)]


def p_bond(u, r, a, b):
    K2 = 2.0 * betaJ * (u[a] @ r) * (u[b] @ r)     # 2K_xy
    return 1.0 - np.exp(-max(K2, 0.0))


bound = np.exp(-2.0 * betaJ * DEG)
worst = 1.0
cfgs = [random_config() for _ in range(40)]
cfgs.append(np.tile(np.array([1.0, 0, 0, 0]), (L, L, 1)))     # fully ordered
for u in cfgs:
    for _ in range(25):
        r = rng.normal(size=4)
        r /= np.linalg.norm(r)
        x, y = rng.integers(0, L, 2)
        p_single = np.prod([1.0 - p_bond(u, r, (x, y), nb) for nb in neighbours(x, y)])
        worst = min(worst, p_single)
note(worst >= bound - 1e-12,
     f"P(cluster = seed | r, config) >= e^(-2 betaJ deg): worst {worst:.6f} >= bound {bound:.6f}")

# growth simulation matches the product formula on one case
u = cfgs[0]
r = rng.normal(size=4)
r /= np.linalg.norm(r)
seed = (1, 2)
p_exact = np.prod([1.0 - p_bond(u, r, seed, nb) for nb in neighbours(seed[0], seed[1])])
hits = 0
NSIM = 40_000
for _ in range(NSIM):
    cluster = {seed}
    frontier = [seed]
    while frontier:
        a = frontier.pop()
        for b in neighbours(*a):
            if b not in cluster and rng.random() < p_bond(u, r, a, b):
                cluster.add(b)
                frontier.append(b)
    hits += (len(cluster) == 1)
emp = hits / NSIM
note(abs(emp - p_exact) < 4.0 * np.sqrt(p_exact * (1 - p_exact) / NSIM) + 1e-9,
     f"cluster growth: empirical singleton rate {emp:.4f} vs product formula {p_exact:.4f}")

# --------------------------------------------------------------------------
# Gap 6: minimal rank of ad_xi on su(N)
# --------------------------------------------------------------------------

print("== Gap 6: minimal rank of ad_xi on su(N) ==")


def su_basis(N):
    basis = []
    for j in range(N):
        for k in range(j + 1, N):
            E = np.zeros((N, N), complex)
            E[j, k] = 1.0
            E[k, j] = -1.0
            basis.append(E / np.sqrt(2.0))
            E = np.zeros((N, N), complex)
            E[j, k] = 1j
            E[k, j] = 1j
            basis.append(E / np.sqrt(2.0))
    for j in range(1, N):
        Dg = np.zeros((N, N), complex)
        Dg[:j, :j] = 1j * np.eye(j)
        Dg[j, j] = -1j * j
        basis.append(Dg / np.sqrt(j * (j + 1)))
    return basis


def ad_rank(xi, basis, tol=1e-9):
    d = len(basis)
    Mad = np.zeros((d, d))
    for b, Tb in enumerate(basis):
        C = xi @ Tb - Tb @ xi
        for a, Ta in enumerate(basis):
            Mad[a, b] = np.real(np.trace(C @ Ta.conj().T))
    svals = np.linalg.svd(Mad, compute_uv=False)
    return int((svals > tol * svals.max()).sum()) if svals.max() > 0 else 0


for N in (2, 3, 4):
    basis = su_basis(N)
    ranks = []
    for _ in range(60):
        c = rng.normal(size=len(basis))
        xi = sum(ci * Ti for ci, Ti in zip(c, basis))
        ranks.append(ad_rank(xi, basis))
    # structured minimizer: xi = i diag(1,...,1, -(N-1)) (two eigenvalue clusters)
    lam = np.ones(N)
    lam[-1] = -(N - 1)
    xi = 1j * np.diag(lam)
    ranks.append(ad_rank(xi, basis))
    rmin = min(ranks)
    expect = 2 if N == 2 else 2 * (N - 1)
    note(rmin == expect,
         f"su({N}): min rank(ad_xi) over {len(ranks)} trials = {rmin} (expect {expect}; "
         f"dim 2 image possible only for su(2))")

print()
print("SUMMARY:", "ALL CHECKS PASSED" if not FAIL else f"{len(FAIL)} FAILURES")
for f in FAIL:
    print("  FAILED:", f)
