r"""Part 2a: eigenspace census of isometric involutions of SU(N).

Setting.  The linear maps of M_N(C) preserving SU(N) are of the four types

    T1(U) = mu P U Q      T2(U) = mu P U^dag Q
    T3(U) = mu P U^* Q    T4(U) = mu P U^T Q          (P, Q unitary, |mu|=1).

We realize each candidate as a REAL (2N^2)x(2N^2) matrix acting on
R^{2N^2} ~ M_N(C) with inner product <A,B> = Re Tr(A^dag B), restrict to the
real span V_N of SU(N), keep maps that (numerically) are involutions,
isometries, and map SU(N) -> SU(N), and histogram k = dim of the (-1)
eigenspace of T restricted to V_N.

The real span (checked numerically at startup):
    N = 2: V_2 = quaternions H, real dim 4.  The fundamental of SU(2) is
           pseudo-real; the real group algebra is M_1(H).  THIS is why k = 1
           is available at N = 2: V_2 is itself a real form, not a complex
           subspace.
    N >= 3: fundamental is of complex type, so span_R SU(N) = M_N(C),
           real dim 2N^2 (18 for N=3, 32 for N=4).

Involution classification (derived, then verified numerically):

 T1: T^2(U) = mu^2 P^2 U Q^2 = U for all U  =>  P^2 = a, Q^2 = b scalars with
     mu^2 ab = 1.  Absorbing phases, every T1 involution is
        T(U) = s Pt U Qt,  s = +-1, Pt, Qt Hermitian unitary involutions.
     With m = #(+1 eigenvalues of Pt), n = #(+1 of Qt), the eigenvalues of T
     on the complex-linear eigenbasis are s * (+-1)(+-1), so
        dim_C V_- = m(N-n) + (N-m)n            (s = +1)
                  = mn + (N-m)(N-n)            (s = -1),   k = 2 dim_C.
     SU(N) preservation forces det(sPt)det(Qt)... i.e. s^N det Pt det Qt = 1:
       N=3: s = (-1)^{m+n}, leaving k in {0, 8, 12}.
       N=2: det Pt det Qt = 1: either Pt,Qt in {+-1} (k in {0,4}) or both
            traceless (Pt = n.sigma, Qt = m.sigma) giving tr T|_H = 0,
            i.e. k = 2.
       N=4: m+n even, s free: k in {0, 12, 16, 20, 32}.

 T2: T^2(U) = |mu|^2 (PQ^dag) U (P^dag Q) = U  =>  P = lambda Q, so
        T(U) = nu R U^dag R,   R unitary, nu^N (det R)^2 = 1,
     ALWAYS an involution.  T is antilinear.
 T3: T(U) = mu P U^* Q with P P^* = eps, Q^* Q = eps, eps = +-1 (eps = -1
     impossible for odd N: antisymmetric unitary would be singular);
     always an involution once the constraint holds.  Antilinear.

 Antilinear rigidity (the mechanism of the theorem): an antilinear isometric
 involution theta on a COMPLEX-stable space C^d is a real structure,
 C^d = V_+ (+) i V_+, so k = dim V_- = d exactly.  For N >= 3 the span is
 all of M_N(C) (complex-stable, d = N^2), so EVERY antilinear candidate has
 k = N^2 (9 for N=3, 16 for N=4): far from 1.  For N = 2 the span H is NOT
 a complex subspace (iH intersects H = {0}), the real-form argument does not
 apply, and T2 restricted to H realizes k = 1 (U -> -R U^dag R) and k = 3
 (U -> +R U^dag R).  Wolff's embedding needs exactly k = 1.

 T4: T^2 = 1 forces Q = c conj(P) with s = mu c = +-1:
        T(U) = s P U^T conj(P),
     conjugate (by U -> P^dag U) to s * transpose; V_-(transpose) =
     antisymmetric matrices, dim_C = N(N-1)/2:
       s = +1: k = N(N-1);  s = -1: k = N(N+1).
     det: det T(U) = s^N det U  =>  N=3: s = +1 only, k = 6.
       N=2: s P U^T conj(P) on H: reduces to type-2 form (U^T = s2 U^dag s2
       on quaternions): k in {1, 3}.  N=4: s free: k in {12, 20}.

 Predicted observable k sets (this file asserts against these):
    N=2: {0, 1, 2, 3, 4}    (k = 1 present: U -> -R U^dag R)
    N=3: {0, 6, 8, 9, 12}   (minimum nonzero k = 6, from T4; k = 1 ABSENT)
    N=4: {0, 12, 16, 20, 32} (k = 1 absent)

 A k = 1 hit for N >= 3 would refute the companion theorem; the code checks
 for it explicitly and re-verifies any such map at tightened tolerance
 before reporting it (loudly).

Also included: "raw" sampling with UNCONSTRAINED Haar (P, Q) and admissible
random mu, demonstrating that involutions have measure zero there (expected
pass count 0 for every type) -- involutions only arise on the constraint
varieties parameterized above, which the derivation shows are exhaustive.

Pure numpy/CPU, float64; no GPU is touched by this part.
"""
import argparse
import time

import numpy as np

from su3.util import bootstrap, mem_report, save_json

RNG = np.random.default_rng(20260812)


# ----------------------------------------------------------------------- #
def haar_unitary(N, rng, n=None):
    shape = (N, N) if n is None else (n, N, N)
    z = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    d = np.diagonal(r, axis1=-2, axis2=-1)
    return q * (d / np.abs(d))[..., None, :]


def haar_su(N, rng, n=None):
    q = haar_unitary(N, rng, n)
    det = np.linalg.det(q)
    return q * np.exp(-1j * np.angle(det) / N)[..., None, None]


def real_vec(M):
    """M (..., N, N) complex -> (..., 2 N^2) real; <A,B> = ReTr(A^dag B) = dot."""
    return np.concatenate([M.real.reshape(*M.shape[:-2], -1),
                           M.imag.reshape(*M.shape[:-2], -1)], axis=-1)


def span_basis(N, rng, n_samp=None):
    n_samp = n_samp or 60 * N * N
    v = real_vec(haar_su(N, rng, n_samp))          # (n, 2N^2)
    u, s, _ = np.linalg.svd(v.T @ v)
    d = int((s > 1e-10 * s[0]).sum())
    return u[:, :d], d                              # orthonormal basis (2N^2, d)


def map_matrix(f, N):
    """Real matrix of U -> f(U) on R^{2N^2} in the real_vec coordinates."""
    T = np.zeros((2 * N * N, 2 * N * N))
    k = 0
    for scal in (1.0, 1j):
        for a in range(N):
            for b in range(N):
                E = np.zeros((N, N), dtype=complex)
                E[a, b] = scal
                T[:, k] = real_vec(f(E))
                k += 1
    return T


def classify(f, N, W, rng, tol=1e-9):
    """Return dict with k and check diagnostics, or None if any check fails."""
    Us = haar_su(N, rng, 24)
    fU = np.stack([f(U) for U in Us])
    uni = np.abs(np.swapaxes(fU.conj(), -2, -1) @ fU
                 - np.eye(N)).max()
    det = np.abs(np.linalg.det(fU) - 1.0).max()
    if uni > tol or det > tol:
        return None
    T = map_matrix(f, N)
    TW = W.T @ T @ W
    span_inv = np.abs(T @ W - W @ TW).max()
    if span_inv > tol:
        return None
    if np.abs(TW @ TW - np.eye(W.shape[1])).max() > tol:
        return None
    if np.abs(TW.T @ TW - np.eye(W.shape[1])).max() > tol:
        return None
    evals, evecs = np.linalg.eigh((TW + TW.T) / 2)
    if np.abs(np.abs(evals) - 1.0).max() > 1e-7:
        return None
    k = int((evals < 0).sum())
    return {"k": k, "checks": {"su_dev": float(max(uni, det)),
                               "span_dev": float(span_inv)},
            "T": T, "evals": evals, "evecs": evecs}


# ----------------------------------------------------------------------- #
def herm_involution(N, m, rng):
    v = haar_unitary(N, rng)
    d = np.diag([1.0] * m + [-1.0] * (N - m))
    return v @ d @ v.conj().T


def family_samples(N, n_per, rng):
    """Yield (family_name, param_desc, f) over the exhaustive involution
    parameterizations derived in the module docstring."""
    for _ in range(n_per):
        m, n = rng.integers(0, N + 1), rng.integers(0, N + 1)
        s = rng.choice([-1.0, 1.0])
        P = herm_involution(N, m, rng)
        Q = herm_involution(N, n, rng)
        yield ("T1_sPUQ", {"m": int(m), "n": int(n), "s": float(s)},
               lambda U, P=P, Q=Q, s=s: s * P @ U @ Q)
    for _ in range(n_per):
        R = haar_unitary(N, rng)
        base = np.exp(-2j * np.angle(np.linalg.det(R)) / N)
        nu = base * np.exp(2j * np.pi * rng.integers(0, N) / N)
        yield ("T2_nuRUdagR", {"nu": complex(nu)},
               lambda U, R=R, nu=nu: nu * R @ U.conj().T @ R)
    for _ in range(n_per):
        eps = -1 if (N % 2 == 0 and rng.random() < 0.5) else 1
        A = haar_unitary(N, rng)
        B = haar_unitary(N, rng)
        if eps == 1:
            P, Q = A @ A.T, B @ B.T
        else:
            J = np.kron(np.eye(N // 2), np.array([[0.0, 1.0], [-1.0, 0.0]]))
            P, Q = A @ J @ A.T, B @ J @ B.T
        detPQ = np.linalg.det(P) * np.linalg.det(Q)
        mu = np.exp(-1j * np.angle(detPQ) / N) \
            * np.exp(2j * np.pi * rng.integers(0, N) / N)
        yield ("T3_muPUconjQ", {"eps": int(eps), "mu": complex(mu)},
               lambda U, P=P, Q=Q, mu=mu: mu * P @ U.conj() @ Q)
    for _ in range(n_per):
        P = haar_unitary(N, rng)
        s = rng.choice([-1.0, 1.0])
        yield ("T4_sPUtP*", {"s": float(s)},
               lambda U, P=P, s=s: s * P @ U.T @ P.conj())


def raw_samples(N, n_per, rng):
    """Unconstrained Haar (P, Q) + admissible discrete mu: involutions should
    NEVER occur here (measure zero)."""
    outs = []
    for _ in range(n_per):
        P, Q = haar_unitary(N, rng), haar_unitary(N, rng)
        dphase = np.angle(np.linalg.det(P) * np.linalg.det(Q))
        mu = np.exp(-1j * dphase / N) * np.exp(2j * np.pi * rng.integers(0, N) / N)
        outs.append(("raw_T1", lambda U, P=P, Q=Q, mu=mu: mu * P @ U @ Q))
        outs.append(("raw_T2", lambda U, P=P, Q=Q, mu=mu: mu * P @ U.conj().T @ Q))
        outs.append(("raw_T3", lambda U, P=P, Q=Q, mu=mu: mu * P @ U.conj() @ Q))
        outs.append(("raw_T4", lambda U, P=P, Q=Q, mu=mu: mu * P @ U.T @ Q))
    return outs


PREDICTED = {2: {0, 1, 2, 3, 4}, 3: {0, 6, 8, 9, 12}, 4: {0, 12, 16, 20, 32}}


def run_census(N, n_per, rng):
    W, d = span_basis(N, rng)
    expected_d = 4 if N == 2 else 2 * N * N
    print(f"N={N}: real span of SU({N}) has dim {d} (expected {expected_d})",
          flush=True)
    assert d == expected_d, "span dimension mismatch"

    fam_hist = {}
    examples = {}
    n_rejected = 0
    for name, par, f in family_samples(N, n_per, rng):
        res = classify(f, N, W, rng)
        if res is None:
            n_rejected += 1
            continue
        k = res["k"]
        fam_hist.setdefault(name, {}).setdefault(k, 0)
        fam_hist[name][k] += 1
        key = (name, k)
        if key not in examples:
            Evecs_full = W @ res["evecs"]           # (2N^2, d) full-space vecs
            examples[key] = {"param": par, "T": res["T"],
                             "evals": res["evals"], "E": Evecs_full}
        if k == 1 and N >= 3:
            print("!" * 70)
            print(f"!!! k = 1 involution found for N = {N} -- would REFUTE the")
            print("!!! no-go theorem. Re-verifying at tightened tolerance ...")
            res2 = classify(f, N, W, rng, tol=1e-12)
            print(f"!!! re-check: {res2 if res2 is None else res2['checks']}, "
                  f"k={None if res2 is None else res2['k']}, param={par}")
            print("!" * 70, flush=True)

    observed = sorted({k for h in fam_hist.values() for k in h})
    raw_pass = {}
    for name, f in raw_samples(N, max(200, n_per), rng):
        res = classify(f, N, W, rng)
        raw_pass.setdefault(name, 0)
        if res is not None:
            raw_pass[name] += 1

    return {"N": N, "span_dim": d,
            "per_family_k_counts": {k: dict(sorted(v.items()))
                                    for k, v in sorted(fam_hist.items())},
            "observed_k": observed,
            "predicted_k": sorted(PREDICTED[N]),
            "prediction_matched": set(observed) == PREDICTED[N],
            "k1_found": 1 in observed,
            "n_family_rejected": n_rejected,
            "raw_random_involution_passes": raw_pass}, examples


def main():
    bootstrap()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_per", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20260812)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    t0 = time.time()
    summary = {}
    for N in (2, 3, 4):
        res, examples = run_census(N, args.n_per, rng)
        summary[f"N{N}"] = res
        print(f"N={N}: observed k = {res['observed_k']} "
              f"(predicted {res['predicted_k']}), "
              f"match={res['prediction_matched']}, "
              f"raw-random passes: {res['raw_random_involution_passes']}",
              flush=True)
        if N in (2, 3):
            # store reusable example reflections for frustration.py
            import os
            from su3.util import OUT_DIR
            npz = {}
            for (name, k), ex in examples.items():
                tag = f"{name}_k{k}"
                npz[f"{tag}__T"] = ex["T"]
                npz[f"{tag}__evals"] = ex["evals"]
                npz[f"{tag}__E"] = ex["E"]
            path = os.path.join(OUT_DIR, f"census_examples_N{N}.npz")
            np.savez_compressed(path, **npz)
            print(f"[saved] {path}", flush=True)

    rep = mem_report("census")
    summary["mem"] = rep
    summary["elapsed_s"] = round(time.time() - t0, 1)
    summary["headline"] = {
        "k_by_N": {N: summary[f"N{N}"]["observed_k"] for N in (2, 3, 4)},
        "k1_only_for_N2": (summary["N2"]["k1_found"]
                           and not summary["N3"]["k1_found"]
                           and not summary["N4"]["k1_found"])}
    save_json("census.json", summary)
    print(f"headline: {summary['headline']}", flush=True)


if __name__ == "__main__":
    main()
