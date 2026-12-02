r"""Part 2b: frustration certificate for embedded-Ising (Wolff/FK) updates.

Setup.  Given an isometric involution T of the ambient span with eigenspaces
V_+ (+) V_-, write U_x = U_x^+ + U_x^-.  Flipping site x means
U_x -> U_x^+ + eps_x U_x^- with eps_x = +-1 (eps_x = -1 is exactly T(U_x),
which stays in SU(N): the embedding is valid for ANY isometric involution).
Because V_+ is orthogonal to V_-, the bond energy of the flipped configuration
is (with our action S = -(beta/N) sum ReTr(U^dag U'), <A,B> = ReTr(A^dag B))

    -(beta/N) [ <U_x^+, U_y^+> + eps_x eps_y <U_x^-, U_y^-> ],

an Ising model with couplings  K_xy = (beta/N) <phi_x^-, phi_y^->,
phi^- = projection of U onto V_-.  The Fortuin-Kasteleyn construction needs
K_xy >= 0 after a site-local gauge eps_x -> sigma_x eps_x, which is possible
iff every closed loop has a positive product of sign(K): we measure the
fraction of elementary plaquettes with negative sign product ("frustrated").

    k = 1:  K_xy = (beta/N) phi_x phi_y with SCALAR phi -> the gauge
            sigma_x = sign(phi_x) makes every coupling >= 0; every plaquette
            sign product is (prod_corners sign(phi)^2) = +1 EXACTLY (bit for
            bit, no epsilons).  This is the SU(2) Wolff reflection
            U -> -R U^dag R and is our positive control.
    k >= 2: <phi_x^-, phi_y^-> is an inner product of k-vectors with
            uncorrelatable signs -> frustration.

Subgroup-embedding case (SU(3), multiplicative embedding U -> A(a_x) U with
a_x in the SU(2) block (i,j)).  The bond energy as a function of (a_x, a_y):

    ReTr((A_x U_x)^dag (A_y U_y)) = const + Re tr_2(a_x^dag a_y m),
    m = 2x2 (i,j) block of M_xy = U_y U_x^dag ,

and with the quaternion projection m_q = rho Omega (heatbath3.py) the form on
quaternionic 4-vectors is  g_x^T Q_xy g_y  with  Q_xy = 2 rho R_Omega,
(R_Omega)_{ab} = <e_a, e_b Omega>, the right-multiplication matrix of Omega.
R_Omega is in SO(4) and its symmetric part is Omega_0 * Id exactly, so
 (i) for ANY unit reflection direction r: r^T Q r = 2 rho Omega_0
     = (beta-independent multiple of) Re tr_2(m): the embedded Ising coupling
     K_xy = (beta/3) Re tr_2(m_q), INDEPENDENT of r;
 (ii) the deviation of Q from a multiple of the identity,
     ||Q - (tr Q/4) Id||_F / ||Q||_F = sqrt(1 - Omega_0^2),
     measures exactly the size of the r-mixing (antisymmetric) part, i.e. how
     badly the "sphere structure" fails: it must vanish for the reflection to
     be a symmetry of the bond action.  For SU(2) itself the analogous
     M = U_y U_x^dag never enters (the site field IS the 4-vector), which is
     why no such failure exists there.
Both (i) and (ii) are also verified NUMERICALLY per bond on subsamples
(explicit 4x4 Q built from basis quaternions, random r).

Frustrated fractions are reported with chain-level errors (B independent
chains; mean over measurements within chain, std/sqrt(B) across chains).

Run: python -m su3.run in repo root:  python -m su3.frustration [--quick]
"""
import argparse
import math
import time

import numpy as np
import torch

from su3.util import bootstrap, mem_report, save_json, OUT_DIR
from su3 import pcm3, su2_min
from su3 import heatbath3 as hb
from su3.census import haar_unitary, haar_su, real_vec, span_basis, \
    map_matrix, classify, herm_involution


# ----------------------------------------------------------------------- #
def build_reflections(rng):
    """Canonical involutions with their expected k, re-verified through the
    census machinery (hard assert on k)."""
    out = {2: [], 3: []}
    W2, d2 = span_basis(2, rng)
    W3, d3 = span_basis(3, rng)
    assert d2 == 4 and d3 == 18

    R = haar_su(2, rng)
    n1 = rng.standard_normal(3)
    n1 /= np.linalg.norm(n1)
    m1 = rng.standard_normal(3)
    m1 /= np.linalg.norm(m1)
    sig = [np.array([[0, 1], [1, 0]], dtype=complex),
           np.array([[0, -1j], [1j, 0]], dtype=complex),
           np.array([[1, 0], [0, -1]], dtype=complex)]
    ns = sum(a * s for a, s in zip(n1, sig))
    ms = sum(a * s for a, s in zip(m1, sig))
    cases2 = [
        ("su2_wolff_k1_R1", 1, lambda U: -U.conj().T),
        ("su2_wolff_k1_Rrand", 1, lambda U, R=R: -R @ U.conj().T @ R),
        ("su2_wrong_k2", 2, lambda U, ns=ns, ms=ms: ns @ U @ ms),
        ("su2_wrong_k3", 3, lambda U: U.conj().T),
    ]
    P4 = haar_unitary(3, rng)
    R3 = haar_unitary(3, rng)
    nu3 = np.exp(-2j * np.angle(np.linalg.det(R3)) / 3)
    P1a = herm_involution(3, 2, rng)
    Q1a = herm_involution(3, 2, rng)
    P1b = herm_involution(3, 2, rng)
    Q1b = herm_involution(3, 3, rng)
    cases3 = [
        ("su3_T4_transpose_k6", 6, lambda U: U.T),
        ("su3_T4_PUtPc_k6", 6, lambda U, P=P4: P @ U.T @ P.conj()),
        ("su3_T1_m2n2_k8", 8, lambda U, P=P1a, Q=Q1a: P @ U @ Q),
        ("su3_T2_Udag_k9", 9, lambda U: U.conj().T),
        ("su3_T2_nuRUdagR_k9", 9, lambda U, R=R3, nu=nu3: nu * R @ U.conj().T @ R),
        ("su3_T1_m2n3_k12", 12, lambda U, P=P1b, Q=Q1b: -P @ U @ Q),
    ]
    for N, W, cases in ((2, W2, cases2), (3, W3, cases3)):
        for name, k_exp, f in cases:
            res = classify(f, N, W, rng, tol=1e-9)
            assert res is not None, f"{name}: failed involution/isometry checks"
            assert res["k"] == k_exp, f"{name}: k={res['k']} != expected {k_exp}"
            E_minus = (W @ res["evecs"])[:, res["evals"] < 0]   # (2N^2, k)
            # consistency of numpy map vs matrix rep on a random group element
            U = haar_su(N, rng)
            dd = np.abs(real_vec(f(U)) - map_matrix(f, N) @ real_vec(U)).max()
            assert dd < 1e-12, f"{name}: map/matrix mismatch {dd}"
            out[N].append({"name": name, "k": k_exp, "E_minus": E_minus})
    return out


# ----------------------------------------------------------------------- #
def real_vec_torch(U):
    """Torch mirror of census.real_vec (same ordering)."""
    sh = U.shape[:-2]
    return torch.cat([U.real.reshape(*sh, -1), U.imag.reshape(*sh, -1)], dim=-1)


@torch.no_grad()
def frustration_of(U, E_minus_t):
    """Frustrated-plaquette fraction per configuration for reflection with
    -1-eigenbasis E_minus_t ((2N^2, k) torch).  Also returns exact counts."""
    v = real_vec_torch(U)                       # (B, L, L, 2N^2)
    phi = v @ E_minus_t                         # (B, L, L, k)
    K0 = (phi * torch.roll(phi, -1, 1)).sum(-1)
    K1 = (phi * torch.roll(phi, -1, 2)).sum(-1)
    scale = torch.maximum(K0.abs().median(), K1.abs().median())
    nzero = int((K0.abs() < 1e-13 * scale).sum() + (K1.abs() < 1e-13 * scale).sum())
    s0 = torch.where(K0 >= 0, 1.0, -1.0)
    s1 = torch.where(K1 >= 0, 1.0, -1.0)
    plaq = s0 * torch.roll(s1, -1, 1) * torch.roll(s0, -1, 2) * s1
    frus = plaq < 0
    frac = frus.double().mean(dim=(1, 2))       # (B,)
    return frac, int(frus.sum()), nzero, float(torch.minimum(K0.abs().min(), K1.abs().min()))


@torch.no_grad()
def subgroup_embedding_stats(U, block=(0, 1)):
    """K = Re tr_2(m_q) sign field of the multiplicative SU(2)-subgroup
    embedding + per-bond sphere-failure D = sqrt(1 - Omega_0^2)."""
    i, j = block
    fracs = None
    Ds = []
    signs = []
    for dim in (1, 2):
        M = torch.roll(U, -1, dim) @ U.conj().transpose(-2, -1)   # U_y U_x^dag
        m00, m01 = M[..., i, i], M[..., i, j]
        m10, m11 = M[..., j, i], M[..., j, j]
        al = 0.5 * (m00 + m11.conj())
        be = 0.5 * (m01 - m10.conj())
        rho = torch.sqrt(al.real**2 + al.imag**2 + be.real**2 + be.imag**2)
        K = al.real                              # = (1/2) Re tr_2(m) = rho*Omega_0
        signs.append(torch.where(K >= 0, 1.0, -1.0))
        Om0 = al.real / rho.clamp_min(1e-300)
        Ds.append(torch.sqrt((1.0 - Om0 * Om0).clamp_min(0.0)))
    s0, s1 = signs
    plaq = s0 * torch.roll(s1, -1, 1) * torch.roll(s0, -1, 2) * s1
    frac = (plaq < 0).double().mean(dim=(1, 2))
    D = torch.stack(Ds, dim=-1)
    return frac, D


def verify_Q_structure(U_np, block=(0, 1), n_r=8, rng=None):
    """Explicit numeric check of the two claims about Q_xy = 2 rho R_Omega on
    a subsample of bonds: (i) r^T Q r = 2 rho Omega_0 for any unit r
    (r-independence of the embedded coupling), (ii) ||Q - (trQ/4)I||/||Q||
    equals sqrt(1 - Omega_0^2)."""
    i, j = block
    e = [np.eye(2, dtype=complex),
         1j * np.array([[0, 1], [1, 0]], dtype=complex),
         1j * np.array([[0, -1j], [1j, 0]], dtype=complex),
         1j * np.array([[1, 0], [0, -1]], dtype=complex)]
    M = np.roll(U_np, -1, axis=1) @ np.swapaxes(U_np.conj(), -2, -1)
    m = M[..., [[i], [j]], [i, j]].reshape(-1, 2, 2)[:2048]
    al = 0.5 * (m[:, 0, 0] + m[:, 1, 1].conj())
    be = 0.5 * (m[:, 0, 1] - m[:, 1, 0].conj())
    mq = np.empty_like(m)
    mq[:, 0, 0], mq[:, 0, 1] = al, be
    mq[:, 1, 0], mq[:, 1, 1] = -be.conj(), al.conj()
    rho = np.sqrt(np.abs(al) ** 2 + np.abs(be) ** 2)
    Om0 = al.real / np.maximum(rho, 1e-300)
    Q = np.empty((len(m), 4, 4))
    for a in range(4):
        for b in range(4):
            Q[:, a, b] = np.einsum("pq,nqp->n", e[a].conj().T @ e[b], mq).real
    trQ = np.trace(Q, axis1=1, axis2=2)
    devQ = Q - (trQ / 4.0)[:, None, None] * np.eye(4)
    D_num = np.linalg.norm(devQ, axis=(1, 2)) / np.maximum(
        np.linalg.norm(Q, axis=(1, 2)), 1e-300)
    D_formula = np.sqrt(np.clip(1.0 - Om0 ** 2, 0.0, None))
    err_D = float(np.abs(D_num - D_formula).max())
    errs_r = []
    for _ in range(n_r):
        r = rng.standard_normal(4)
        r /= np.linalg.norm(r)
        rQr = np.einsum("a,nab,b->n", r, Q, r)
        errs_r.append(np.abs(rQr - 2.0 * rho * Om0).max()
                      / max(np.abs(rQr).max(), 1e-300))
    return err_D, float(max(errs_r))


# ----------------------------------------------------------------------- #
def chain_stats(fracs):
    """fracs: (n_meas, B) -> (mean, err) over independent chains."""
    cm = fracs.mean(axis=0)
    return float(cm.mean()), float(cm.std(ddof=1) / math.sqrt(len(cm)))


def main():
    bootstrap()
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--L", type=int, default=24)
    ap.add_argument("--B", type=int, default=48)
    ap.add_argument("--betas3", type=str, default="1.0,3.0,4.5,5.1,5.7")
    ap.add_argument("--betas2", type=str, default="1.2,2.2")
    ap.add_argument("--only2", action="store_true",
                    help="SU(2) part only (e.g. re-run on su2/ Wolff configs)")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--seed", type=int, default=20260813)
    args = ap.parse_args()
    if args.device.startswith("cuda"):
        from snf_xy.vram_gate import wait_for_vram
        wait_for_vram(min_free_mib=6000, poll_s=60)
    dev = args.device if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev)
    gen.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    n_meas = 12 if args.quick else 20
    gap = 4 if args.quick else 5
    n_therm = 400 if args.quick else 700
    t0 = time.time()

    refl = build_reflections(rng)
    for N in (2, 3):
        for c in refl[N]:
            c["Et"] = torch.tensor(c["E_minus"], dtype=torch.float64, device=dev)
    print("reflections built and re-verified (k as expected)", flush=True)
    results = {"meta": vars(args) | {"n_meas": n_meas, "gap": gap,
                                     "n_therm": n_therm, "device": dev}}

    # ---------------- SU(2) ---------------- #
    # Config sources: (a) local su2_min heat bath (self-contained); (b) the
    # parallel su2/ package's Wolff cluster sampler, if importable (it landed
    # mid-run; fall back silently to (a)-only if it is in flux).
    su2_sources = [("hb", None)]
    try:
        import os
        import sys
        from su3.util import REPO
        su2dir = os.path.join(REPO, "su2")
        if su2dir not in sys.path:      # their modules import each other flat
            sys.path.insert(0, su2dir)
        import pcm as su2pcm
        import wolff_su2
        su2_sources.append(("wolff", (su2pcm, wolff_su2)))
        print("su2/ package found: also measuring on su2.wolff_su2 configs",
              flush=True)
    except Exception as exc:
        print(f"su2/ package not usable ({exc!r}); using local su2_min only",
              flush=True)

    for beta in [float(b) for b in args.betas2.split(",")]:
        for source, mods in su2_sources:
            if source == "hb":
                U, masks = su2_min.su2_thermalize(args.B, args.L, beta, dev, gen,
                                                  n_therm=n_therm)
            else:
                su2pcm, wolff_su2 = mods
                uq = su2pcm.random_config(args.B, args.L, device=dev)
                for _ in range(max(200, n_therm // 4)):
                    uq, _ = wolff_su2.wolff_update(uq, beta)
                U = su2pcm.to_matrix(su2pcm.normalize_(uq))
            accum = {c["name"]: [] for c in refl[2]}
            counts = {c["name"]: [0, 0, np.inf] for c in refl[2]}
            for _ in range(n_meas):
                if source == "hb":
                    for _ in range(gap):
                        U, _ = su2_min.su2_heatbath_sweep(U, beta, masks, gen)
                        U = su2_min.su2_overrelax_sweep(U, masks)
                else:
                    for _ in range(3 * gap):
                        uq, _ = wolff_su2.wolff_update(uq, beta)
                    U = su2pcm.to_matrix(su2pcm.normalize_(uq))
                for c in refl[2]:
                    frac, nfr, nz, minK = frustration_of(U, c["Et"])
                    accum[c["name"]].append(frac.cpu().numpy())
                    counts[c["name"]][0] += nfr
                    counts[c["name"]][1] += nz
                    counts[c["name"]][2] = min(counts[c["name"]][2], minK)
            for c in refl[2]:
                m, e = chain_stats(np.stack(accum[c["name"]]))
                nfr, nz, minK = counts[c["name"]]
                npl = n_meas * args.B * args.L * args.L
                results[f"su2_beta{beta}_{source}_{c['name']}"] = {
                    "k": c["k"], "frustrated_fraction": m, "err": e,
                    "frustrated_count_exact": int(nfr), "n_plaquettes": npl,
                    "zero_couplings": int(nz), "min_abs_K": minK}
                print(f"SU(2) beta={beta} [{source}] {c['name']} (k={c['k']}): "
                      f"f = {m:.6f} +- {e:.6f}  [count {nfr}/{npl}, minK {minK:.2e}]",
                      flush=True)

    # ---------------- SU(3) ---------------- #
    for beta in ([] if args.only2 else [float(b) for b in args.betas3.split(",")]):
        U, masks = hb.thermalize(args.B, args.L, beta, dev, gen,
                                 n_therm=n_therm, n_or=1)
        accum = {c["name"]: [] for c in refl[3]}
        sub_accum = {blk: [] for blk in ((0, 1), (0, 2), (1, 2))}
        D_pool = []
        for it in range(n_meas):
            for _ in range(gap):
                U, _ = hb.sweep(U, beta, masks, gen, n_or=1)
            for c in refl[3]:
                frac, nfr, nz, minK = frustration_of(U, c["Et"])
                accum[c["name"]].append(frac.cpu().numpy())
            for blk in sub_accum:
                frac, D = subgroup_embedding_stats(U, blk)
                sub_accum[blk].append(frac.cpu().numpy())
                if blk == (0, 1):
                    D_pool.append(D.cpu().numpy().ravel())
        for c in refl[3]:
            m, e = chain_stats(np.stack(accum[c["name"]]))
            results[f"su3_beta{beta}_{c['name']}"] = {
                "k": c["k"], "frustrated_fraction": m, "err": e}
            print(f"SU(3) beta={beta} {c['name']} (k={c['k']}): "
                  f"f = {m:.6f} +- {e:.6f}", flush=True)
        for blk in sub_accum:
            m, e = chain_stats(np.stack(sub_accum[blk]))
            results[f"su3_beta{beta}_subgroup{blk}"] = {
                "frustrated_fraction": m, "err": e}
            print(f"SU(3) beta={beta} subgroup-embedding block {blk}: "
                  f"f = {m:.6f} +- {e:.6f}", flush=True)
        D_pool = np.concatenate(D_pool)
        qs = np.quantile(D_pool, [0.1, 0.5, 0.9])
        results[f"su3_beta{beta}_Qdeviation"] = {
            "mean": float(D_pool.mean()), "std": float(D_pool.std()),
            "q10": float(qs[0]), "median": float(qs[1]), "q90": float(qs[2])}
        hist, edges = np.histogram(D_pool, bins=40, range=(0.0, 1.0), density=True)
        np.savez_compressed(f"{OUT_DIR}/Ddist_beta{beta}.npz",
                            hist=hist, edges=edges)
        print(f"SU(3) beta={beta} ||Q - trQ/4||/||Q||: mean {D_pool.mean():.4f}, "
              f"median {qs[1]:.4f}, q10 {qs[0]:.4f}, q90 {qs[2]:.4f}", flush=True)
        # structural checks of Q on this beta's last configuration
        err_D, err_r = verify_Q_structure(U[:2].cpu().numpy(), rng=rng)
        results[f"su3_beta{beta}_Qchecks"] = {"D_formula_vs_numeric": err_D,
                                              "r_independence": err_r}
        print(f"  Q checks: |D_num - D_formula|_max = {err_D:.2e}, "
              f"r-independence dev = {err_r:.2e}", flush=True)

    rep = mem_report("frustration")
    results["mem"] = rep
    results["elapsed_s"] = round(time.time() - t0, 1)
    save_json(f"frustration{('_' + args.tag) if args.tag else ''}.json", results)


if __name__ == "__main__":
    main()
