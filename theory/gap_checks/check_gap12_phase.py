# check_gap12_phase.py -- numerical sanity checks for gap_closure.tex, Gaps 1-2
# (E-r2b determinant-phase branch, E-r2a degenerate strata, and the minimal-norm
# log shift).  CPU only, float64, numpy only.  Evidence, not proof: the proofs
# are in theory/gap_closure.tex; these checks exercise them for N = 2..7.
#
# New file created by the gap-closure round; it does not modify any other file.

import numpy as np
from itertools import combinations

rng = np.random.default_rng(20260813)
PI = np.pi
FAIL = []


def note(ok, msg):
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {msg}")
    if not ok:
        FAIL.append(msg)


# --------------------------------------------------------------------------
# claimed maximizer (branch A / descending branch B), as in transport_sun.tex
# and su3/transport_su3.py::_phase_solve, reimplemented independently in numpy
# --------------------------------------------------------------------------

def phi_star(d, sigma):
    """maximize sum_i d_i cos(phi_i) s.t. sum_i phi_i = sigma (mod 2pi),
    for sigma in [0, pi], d sorted descending, all > 0.  Returns phi."""
    d = np.asarray(d, float)
    dmin = d[-1]
    sc = np.arcsin(np.clip(dmin / d, -1.0, 1.0)).sum()

    def F(lam):
        return np.arcsin(np.clip(lam / d, -1.0, 1.0)).sum()

    def G(lam):
        a = np.arcsin(np.clip(lam / d, -1.0, 1.0))
        return a[:-1].sum() + PI - a[-1]

    def Gp(lam):
        u = 1.0 / np.sqrt(np.maximum(d * d - lam * lam, 1e-300))
        return u[:-1].sum() - u[-1]

    if sigma <= sc:
        lo, hi = 0.0, dmin
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if F(mid) < sigma:
                lo = mid
            else:
                hi = mid
        lam = 0.5 * (lo + hi)
        phi = np.arcsin(np.clip(lam / d, -1.0, 1.0))
    else:
        if Gp(0.0) <= 0.0:
            lam_peak = 0.0
        else:
            lo, hi = 0.0, dmin
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if Gp(mid) > 0.0:
                    lo = mid
                else:
                    hi = mid
            lam_peak = 0.5 * (lo + hi)
        lo, hi = lam_peak, dmin  # G decreasing on [lam_peak, dmin]
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if G(mid) > sigma:
                lo = mid
            else:
                hi = mid
        lam = 0.5 * (lo + hi)
        phi = np.arcsin(np.clip(lam / d, -1.0, 1.0))
        phi[-1] = PI - phi[-1]
    return phi


def V_star(d, sigma):
    phi = phi_star(d, sigma)
    return float((np.asarray(d) * np.cos(phi)).sum())


# --------------------------------------------------------------------------
# exhaustive critical-point audit on the torus: all stationary configurations
# phi_i in {theta_i, pi - theta_i} (lambda >= 0) and their mirrors, at every
# real sum s = +-sigma + 2 pi k, including windings; grid + local bisection.
# --------------------------------------------------------------------------

def critical_audit_max(d, sigma, n_grid=6001):
    d = np.asarray(d, float)
    N = d.size
    dmin = d[-1]
    lam = np.linspace(0.0, dmin, n_grid)
    theta = np.arcsin(np.clip(lam[None, :] / d[:, None], -1.0, 1.0))  # (N, n_grid)
    cos_t = np.sqrt(np.maximum(1.0 - (lam[None, :] / d[:, None]) ** 2, 0.0))
    best = -np.inf

    for ssize in range(N + 1):
        for S in combinations(range(N), ssize):
            sgn = np.ones(N)
            sgn[list(S)] = -1.0
            total = (sgn[:, None] * theta).sum(0) + PI * ssize      # sum of angles
            val = (d[:, None] * sgn[:, None] * cos_t).sum(0)        # objective
            for base in (sigma, -sigma):
                kmin = int(np.ceil((total.min() - base) / (2 * PI) - 1e-12))
                kmax = int(np.floor((total.max() - base) / (2 * PI) + 1e-12))
                for k in range(kmin, kmax + 1):
                    s = base + 2 * PI * k
                    diff = total - s
                    sign = np.sign(diff)
                    hits = np.nonzero(sign[:-1] * sign[1:] <= 0)[0]
                    for i in hits:
                        # refine the crossing in [lam_i, lam_{i+1}] by bisection
                        lo, hi = lam[i], lam[i + 1]
                        flo = diff[i]
                        for _ in range(60):
                            mid = 0.5 * (lo + hi)
                            th = np.arcsin(np.clip(mid / d, -1.0, 1.0))
                            fmid = (sgn * th).sum() + PI * ssize - s
                            if (fmid > 0) == (flo > 0):
                                lo, flo = mid, fmid
                            else:
                                hi = mid
                        lmid = 0.5 * (lo + hi)
                        ct = np.sqrt(np.maximum(1.0 - (lmid / d) ** 2, 0.0))
                        v = float((d * sgn * ct).sum())
                        if v > best:
                            best = v
    return best


# --------------------------------------------------------------------------
# projected-gradient ascent on the torus (independent of the enumeration)
# --------------------------------------------------------------------------

def gradient_max(d, sigma, n_starts=256, n_iter=800):
    d = np.asarray(d, float)
    N = d.size
    phi = rng.uniform(-2 * PI, 2 * PI, size=(n_starts, N))
    phi[0] = phi_star(d, sigma)          # include the claimed maximizer
    phi[1] = -phi[0]
    phi[2] = 0.0
    phi[2, -1] = PI                       # pure flip
    # enforce the constraint exactly (mod 2pi) at the start
    excess = phi.sum(1) - sigma
    shift = 2 * PI * np.round(excess / (2 * PI))
    phi[:, 0] -= excess - shift
    eta = 0.2 / d.max()
    for _ in range(n_iter):
        g = -d[None, :] * np.sin(phi)
        g -= g.mean(1, keepdims=True)     # project onto sum = const
        phi += eta * g
    vals = (d[None, :] * np.cos(phi)).sum(1)
    return float(vals.max())


# --------------------------------------------------------------------------
# 1. torus problem: claimed branch vs exhaustive audit and gradient ascent
# --------------------------------------------------------------------------

print("== Gap 1: determinant-phase global branch, torus level ==")
worst_gap = 0.0
n_cases = 0
for N in range(2, 8):
    dsets = []
    for _ in range(10):
        dsets.append(np.sort(np.exp(rng.uniform(-2.0, 1.0, N)))[::-1])
    dsets.append(np.ones(N))                                   # all equal
    dsets.append(np.sort(1.0 + 0.01 * rng.uniform(0, 1, N))[::-1])  # near-equal
    tiny = np.sort(np.exp(rng.uniform(-0.5, 0.5, N)))[::-1]
    tiny[-1] = 1e-3                                            # tiny d_min
    dsets.append(tiny)
    tied = np.sort(np.exp(rng.uniform(-0.5, 0.5, N)))[::-1]
    tied[-1] = tied[-2] = 0.5                                  # exact tie at min
    dsets.append(tied)
    for d in dsets:
        d = np.asarray(d, float)
        sc = float(np.arcsin(np.clip(d[-1] / d, -1, 1)).sum())
        sigmas = [0.0, 1e-3, 0.3 * PI, 0.9 * PI, 0.999 * PI, PI]
        if sc < PI:
            sigmas += [max(0.0, sc - 1e-3), min(PI, sc + 1e-3), sc]
        for sigma in sigmas:
            v_claim = V_star(d, sigma)
            v_audit = critical_audit_max(d, sigma)
            gap = v_audit - v_claim
            worst_gap = max(worst_gap, gap)
            n_cases += 1
note(worst_gap < 1e-7,
     f"audit max never beats claimed branch: worst (audit - claimed) = {worst_gap:.3e} over {n_cases} cases")

worst_gap2 = 0.0
n2 = 0
for N in (3, 5, 6):
    for _ in range(6):
        d = np.sort(np.exp(rng.uniform(-2.0, 1.0, N)))[::-1]
        sigma = float(rng.uniform(0, PI))
        v_claim = V_star(d, sigma)
        v_grad = gradient_max(d, sigma)
        worst_gap2 = max(worst_gap2, v_grad - v_claim)
        n2 += 1
note(worst_gap2 < 1e-6,
     f"gradient ascent never beats claimed branch: worst = {worst_gap2:.3e} over {n2} cases")

# winding local maxima exist for N = 5 (all-acute with sum sigma + 2pi)
d = np.ones(5)
sigma = 0.4 * PI
th_wind = (sigma + 2 * PI) / 5.0
ok = th_wind < PI / 2  # all-acute, hence a genuine local max by the Hessian test
v_wind = 5 * np.cos(th_wind)
v_glob = V_star(d, sigma)
note(ok and v_wind < v_glob,
     f"N=5 winding local max exists (theta={th_wind:.3f}<pi/2) and is beaten: {v_wind:.6f} < {v_glob:.6f}")

# worked case from transport_sun.tex: d=(2,1.5,0.05), delta=0.98pi
d = np.array([2.0, 1.5, 0.05])
sigma = 0.98 * PI
v_opt = V_star(d, sigma)
phi_naive = np.full(3, -sigma / 3.0)   # value is even in the common sign
v_naive = float((d * np.cos(phi_naive)).sum())
print(f"      worked case d=(2,1.5,0.05), sigma=0.98pi: V_opt={v_opt:.6f}, "
      f"V_naive={v_naive:.6f}, difference={v_opt - v_naive:.3f} (tex quotes 1.61)")
note(abs((v_opt - v_naive) - 1.61) < 0.02, "worked-case gap matches the 1.61 quoted in transport_sun.tex")

# sigma = pi structure: flip iff R0 = sum_{i<N} d_N/d_i <= 1
d = np.array([3.0, 2.0, 1.0])          # R0 = 5/6 <= 1  -> pure flip
phi = phi_star(d, PI)
note(np.allclose(phi, [0, 0, PI], atol=1e-8),
     f"sigma=pi, R0<=1: maximizer is the pure flip, phi={np.round(phi, 6)}")
d = np.array([1.2, 1.1, 1.0])          # R0 = 1.742 > 1  -> acute mirror pair
phi = phi_star(d, PI)
v_pair = float((d * np.cos(phi)).sum())
v_flip = d[0] + d[1] - d[2]
note(phi[-1] < PI / 2 + 1e-9 and v_pair > v_flip + 1e-6,
     f"sigma=pi, R0>1: maximizer acute (phi={np.round(phi, 4)}), V={v_pair:.6f} beats flip {v_flip:.4f}")
v_audit = critical_audit_max(d, PI)
note(abs(v_audit - v_pair) < 1e-7, f"sigma=pi, R0>1: audit agrees, {v_audit:.8f} vs {v_pair:.8f}")

# --------------------------------------------------------------------------
# 2. matrix level: Omega = A diag(e^{i phi*}) B^dag is the global max on SU(N)
# --------------------------------------------------------------------------

print("== Gap 1: matrix level ==")


def su_project(Y):
    """traceless anti-Hermitian part."""
    Z = 0.5 * (Y - Y.conj().T)
    return Z - (np.trace(Z) / Y.shape[0]) * np.eye(Y.shape[0])


def expm_antiherm(X):
    """exp(X) for anti-Hermitian X, via the Hermitian eigenproblem of -iX."""
    w, V = np.linalg.eigh(-1j * X)
    return (V * np.exp(1j * w)[None, :]) @ V.conj().T


def riemann_ascent(Sigma, n_starts=40, n_iter=400):
    N = Sigma.shape[0]
    best = -np.inf
    for k in range(n_starts):
        Z = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        Q, R = np.linalg.qr(Z)
        Q = Q * (np.diag(R) / np.abs(np.diag(R)))[None, :].conj()
        U = Q / np.linalg.det(Q) ** (1.0 / N)
        eta0 = 0.5 / np.abs(np.linalg.svd(Sigma, compute_uv=False)).max()
        for it in range(n_iter):
            M = U.conj().T @ Sigma
            Y = su_project(M)
            eta = eta0 if it < n_iter // 2 else 0.2 * eta0
            U = U @ expm_antiherm(eta * Y)
        best = max(best, float(np.real(np.trace(U.conj().T @ Sigma))))
    return best


def claimed_Omega(Sigma):
    A, dv, Bh = np.linalg.svd(Sigma)
    delta = np.angle(np.linalg.det(A @ Bh))
    sigma = abs(delta)
    phi = phi_star(dv, sigma)
    sgn = 1.0 if delta >= 0 else -1.0
    W = np.diag(np.exp(-1j * sgn * phi))
    Om = A @ W @ Bh
    return Om, dv, float(np.real(np.trace(Om.conj().T @ Sigma)))


for N in (3, 4, 5):
    worst = 0.0
    feas = 0.0
    for _ in range(4):
        Sigma = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        Om, dv, v_claim = claimed_Omega(Sigma)
        feas = max(feas,
                   float(np.abs(Om.conj().T @ Om - np.eye(N)).max()),
                   abs(np.linalg.det(Om) - 1.0))
        v_best = riemann_ascent(Sigma)
        worst = max(worst, v_best - v_claim)
    note(feas < 1e-10, f"N={N}: claimed Omega is in SU(N) (feasibility {feas:.2e})")
    note(worst < 1e-7, f"N={N}: Riemannian ascent never beats claimed value (worst gap {worst:.2e})")

# --------------------------------------------------------------------------
# 3. Gap 2: repeated singular values -- frame independence of the maximizer
# --------------------------------------------------------------------------

print("== Gap 2: degenerate strata ==")


def haar_unitary(N):
    Z = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    Q, R = np.linalg.qr(Z)
    return Q * (np.diag(R) / np.abs(np.diag(R)))[None, :].conj()


worst = 0.0
for trial in range(6):
    N = 4
    A0, B0 = haar_unitary(N), haar_unitary(N)
    D = np.diag([2.0, 1.0, 1.0, 1.0])         # triple degeneracy
    Sigma = A0 @ D @ B0.conj().T
    Om1, _, v1 = claimed_Omega(Sigma)
    # reframe the degenerate block by a random 3x3 unitary and recompute
    Q = np.eye(N, dtype=complex)
    Q[1:, 1:] = haar_unitary(3)
    Om2, _, v2 = claimed_Omega((A0 @ Q) @ D @ (B0 @ Q).conj().T)
    worst = max(worst, float(np.abs(Om1 - Om2).max()), abs(v1 - v2))
note(worst < 1e-9, f"repeated singular values: maximizer frame-independent to {worst:.2e}")

# det Sigma = 0, one-dimensional kernel: unique maximizer, ascent agrees
N = 3
A0, B0 = haar_unitary(N), haar_unitary(N)
D = np.diag([2.0, 1.0, 0.0])
Sigma = A0 @ D @ B0.conj().T
delta = np.angle(np.linalg.det(A0 @ B0.conj().T))
W = np.diag([1.0, 1.0, np.exp(-1j * delta)])
Om_claim = A0 @ W @ B0.conj().T
v_claim = float(np.real(np.trace(Om_claim.conj().T @ Sigma)))
v_best = riemann_ascent(Sigma, n_starts=30, n_iter=500)
note(abs(v_claim - 3.0) < 1e-10 and v_best < v_claim + 1e-7,
     f"det=0, r=1: value = sum d_i = 3 ({v_claim:.10f}), ascent max {v_best:.10f}")

# continuity across the r = 1 stratum: d_min -> 0 with fixed frames
errs = []
for eps in (1e-2, 1e-4, 1e-6):
    Deps = np.diag([2.0, 1.0, eps])
    Om_eps, _, _ = claimed_Omega(A0 @ Deps @ B0.conj().T)
    errs.append(float(np.abs(Om_eps - Om_claim).max()))
note(errs[0] > errs[1] > errs[2] and errs[2] < 1e-5,
     f"continuity at the r=1 stratum: |Omega(eps)-Omega(0)| = {errs[0]:.2e}, {errs[1]:.2e}, {errs[2]:.2e}")

# --------------------------------------------------------------------------
# 4. Gap 1b: minimal-norm branch shift (subtract 2pi from the m largest)
# --------------------------------------------------------------------------

print("== Gap 1b: minimal-norm log shift ==")


def prescription(theta):
    th = np.asarray(theta, float)
    N = th.size
    m = int(np.round(th.sum() / (2 * PI)))
    n = np.zeros(N)
    order = np.argsort(-th)
    if m > 0:
        n[order[:m]] = 1.0
    elif m < 0:
        n[order[N + m:]] = -1.0
    return th - 2 * PI * n


def enum_min_norm(theta, K=3):
    th = np.asarray(theta, float)
    N = th.size
    m = int(np.round(th.sum() / (2 * PI)))
    grids = np.meshgrid(*([np.arange(-K, K + 1)] * N), indexing="ij")
    n = np.stack([g.ravel() for g in grids], axis=-1)
    n = n[n.sum(1) == m]
    cand = th[None, :] - 2 * PI * n
    return float((cand ** 2).sum(1).min())


worst = 0.0
count = 0
for N in range(2, 7):
    for _ in range(60):
        m = int(rng.integers(-(N // 2), N // 2 + 1))
        x = rng.uniform(-PI, PI, N)
        x[-1] = 2 * PI * m - x[:-1].sum()
        if not (-PI < x[-1] <= PI):
            continue
        th = x
        v_pres = float((prescription(th) ** 2).sum())
        v_enum = enum_min_norm(th)
        worst = max(worst, v_pres - v_enum)
        count += 1
note(worst < 1e-9, f"prescription = enumeration minimum in all {count} cases (worst excess {worst:.2e})")

# engineered tie at the cut: two choices, equal norms
th = np.array([2.0, 2.0, -1.0, 2 * PI - 3.0])
th[-1] = 2 * PI * 1 - th[:-1].sum()
if -PI < th[-1] <= PI:
    n1 = np.array([1.0, 0.0, 0.0, 0.0])
    n2 = np.array([0.0, 1.0, 0.0, 0.0])
    v1 = float(((th - 2 * PI * n1) ** 2).sum())
    v2 = float(((th - 2 * PI * n2) ** 2).sum())
    note(abs(v1 - v2) < 1e-12, f"tie at the cut theta_(m)=theta_(m+1): equal norms {v1:.6f} = {v2:.6f}")

print()
print("SUMMARY:", "ALL CHECKS PASSED" if not FAIL else f"{len(FAIL)} FAILURES")
for f in FAIL:
    print("  FAILED:", f)
