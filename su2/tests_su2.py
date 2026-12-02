"""Test suite for the SU(2) PCM module (su2/pcm.py, su2/wolff_su2.py).

Runs in well under a minute on a small lattice / small batch.  Exit code 0
iff every test passes.  Analytic targets:

  * strong coupling: internal energy per link E(beta) with beta_t = beta/2
    (= beta_SU(2)),
        E = beta_t/2 + beta_t^3/6 + beta_t^5/6 + O(beta_t^7)
    [arXiv:2308.14628 eq. (29), from the Rossi-Vicari / Green-Samuel strong
    coupling series].  Leading order beta/4 = beta/N (O(N) with N=4); the
    single-link (Bessel) ratio I2/I1 gives beta/4 - beta^3/96, and the lattice
    loop corrections raise the beta^3 coefficient to +1/48 in our beta.
  * weak coupling (3-loop):
        E = 1 - 3/(8 beta_t) [1 + 1/(16 beta_t) + (1/64 + (3/16) Q1
            + (1/8) Q2)/beta_t^2] + O(beta_t^-4),
    Q1 = 0.0958876, Q2 = -0.067 [arXiv:2308.14628 eq. (30)].  Leading term
    1 - 3/(4 beta) = 1 - (N-1)/(4 beta): one transverse spin-wave mode per
    N-1 = 3 directions.
"""

import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]

import numpy as np
import torch

import pcm
import wolff_su2 as ws

RESULTS = []


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    RESULTS.append((name, bool(ok), detail))


def E_strong(beta):
    bt = 0.5 * beta
    return bt / 2 + bt**3 / 6 + bt**5 / 6


def E_weak(beta):
    bt = 0.5 * beta
    Q1, Q2 = 0.0958876, -0.067
    return 1.0 - 3.0 / (8 * bt) * (1 + 1 / (16 * bt)
                                   + (1 / 64 + 3 / 16 * Q1 + 1 / 8 * Q2) / bt**2)


# --------------------------------------------------------------------------- #
def test_encoding():
    bad = []
    for fn in sorted(os.listdir(HERE)):
        if not fn.endswith(".py"):
            continue
        raw = open(os.path.join(HERE, fn), "rb").read()
        if b"\x00" in raw:
            bad.append(fn + ":null-byte")
            continue
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            bad.append(fn + ":not-utf8")
    check("encoding_utf8_no_null", not bad, f"files checked in su2/, bad={bad}")


def test_retr_identity(device):
    u = pcm.random_config(4096, 1, device)[:, 0, 0, :]
    v = pcm.random_config(4096, 1, device)[:, 0, 0, :]
    U, V = pcm.to_matrix(u), pcm.to_matrix(v)
    retr = torch.einsum("bij,bij->b", U.conj(), V).real  # Tr(U^dag V)
    err = (retr - 2.0 * (u * v).sum(-1)).abs().max().item()
    check("retr_eq_2udotv", err < 1e-12, f"max|ReTr(U^dag V)-2u.v|={err:.2e}")


def test_roundtrip(device):
    u = pcm.random_config(64, 8, device)
    U = pcm.to_matrix(u)
    back = pcm.from_matrix(U)
    e1 = (back - u).abs().max().item()
    eye = torch.eye(2, dtype=U.dtype, device=device)
    e2 = (torch.matmul(U.conj().transpose(-2, -1), U) - eye).abs().max().item()
    det = U[..., 0, 0] * U[..., 1, 1] - U[..., 0, 1] * U[..., 1, 0]
    e3 = (det - 1.0).abs().max().item()
    ok = e1 < 1e-14 and e2 < 1e-14 and e3 < 1e-14
    check("quaternion_matrix_roundtrip", ok,
          f"roundtrip={e1:.2e} |U^dag U-1|={e2:.2e} |det-1|={e3:.2e}")


def test_reflection(device):
    B, L = 16, 8
    u = pcm.random_config(B, L, device)
    r = pcm.random_unit4(B, device, u.dtype)
    ur = pcm.reflect(u, r)
    e_inv = (pcm.reflect(ur, r) - u).abs().max().item()
    e_norm = (ur.norm(dim=-1) - 1.0).abs().max().item()
    R = pcm.to_matrix(r)[:, None, None]
    U = pcm.to_matrix(u)
    mat = -torch.matmul(R, torch.matmul(U.conj().transpose(-2, -1), R))
    e_mat = (pcm.to_matrix(ur) - mat).abs().max().item()
    eye = torch.eye(2, dtype=mat.dtype, device=device)
    Ur = pcm.to_matrix(ur)
    e_su2 = max((torch.matmul(Ur.conj().transpose(-2, -1), Ur) - eye).abs().max().item(),
                (Ur[..., 0, 0] * Ur[..., 1, 1] - Ur[..., 0, 1] * Ur[..., 1, 0] - 1.0)
                .abs().max().item())
    ok = e_inv < 1e-13 and e_norm < 1e-13 and e_mat < 1e-13 and e_su2 < 1e-13
    check("reflection_involution_isometry_matrixform", ok,
          f"involution={e_inv:.2e} |norm-1|={e_norm:.2e} "
          f"|refl(u)-(-R U^dag R)|={e_mat:.2e} SU2-closure={e_su2:.2e}")


def test_cold_sanity(device):
    B, L, beta = 3, 6, 1.37
    u = pcm.cold_config(B, L, device)
    eE = (pcm.energy_density(u, beta) - 1.0).abs().max().item()
    eS = (pcm.action(u, beta) + beta * 2 * L * L).abs().max().item()
    check("cold_config_E1_S", eE == 0.0 and eS < 1e-12,
          f"|E-1|={eE:.1e} |S+2Vbeta|={eS:.1e}")


def test_global_reflection_invariance(device):
    B, L, beta = 8, 16, 2.1
    u = pcm.random_config(B, L, device)
    r = pcm.random_unit4(B, device, u.dtype)
    dS = (pcm.action(pcm.reflect(u, r), beta) - pcm.action(u, beta)).abs().max().item()
    check("global_reflection_preserves_action", dS < 1e-9,
          f"max|dS|={dS:.2e} (global reflection = symmetry of S)")


def test_whole_lattice_cluster(device):
    B, L = 32, 4
    V = L * L
    n_full = n_tot = 0
    max_ds = 0.0
    beta = 50.0
    u = pcm.cold_config(B, L, device)
    for _ in range(30):
        S0 = pcm.action(u, beta)
        u, sizes, _ = ws.wolff_update(u, beta, return_mask=True)
        S1 = pcm.action(u, beta)
        full = sizes == V
        n_full += int(full.sum())
        n_tot += B
        if full.any():
            max_ds = max(max_ds, (S1 - S0)[full].abs().max().item())
    frac_cold = n_full / n_tot
    # repeat on non-uniform thermalized configs at moderate beta
    beta2 = 6.0
    u = pcm.random_config(B, L, device)
    masks = ws.checkerboard_masks(L, L, device)
    for _ in range(30):
        u, _ = ws.metropolis_sweep(u, beta2, 0.4, masks)
    n_full2 = 0
    for _ in range(40):
        S0 = pcm.action(u, beta2)
        u, sizes, _ = ws.wolff_update(u, beta2, return_mask=True)
        S1 = pcm.action(u, beta2)
        full = sizes == V
        n_full2 += int(full.sum())
        if full.any():
            max_ds = max(max_ds, (S1 - S0)[full].abs().max().item())
    ok = frac_cold >= 0.5 and n_full2 >= 1 and max_ds < 1e-8
    check("wolff_whole_lattice_cluster_dS0", ok,
          f"full-cluster events: cold@beta=50 {n_full}/{n_tot}, "
          f"thermal@beta=6 {n_full2}; max|dS|={max_ds:.2e}")


# --------------------------------------------------------------------------- #
def _chain_stats(series):
    """series: (n_meas, B) numpy -> (mean, err) treating chains as independent."""
    cm = series.mean(axis=0)
    B = cm.size
    return float(cm.mean()), float(cm.std(ddof=1) / math.sqrt(B))


def _run_wolff(u, beta, n_therm, n_meas, per_meas):
    for _ in range(n_therm):
        u, _ = ws.wolff_update(u, beta)
    E = np.empty((n_meas, u.shape[0]))
    X = np.empty((n_meas, u.shape[0]))
    for i in range(n_meas):
        for _ in range(per_meas):
            u, _ = ws.wolff_update(u, beta)
        if (i + 1) % 64 == 0:
            pcm.normalize_(u)
        E[i] = pcm.energy_density(u).cpu().numpy()
        X[i] = pcm.chi_samples(u).cpu().numpy()
    return u, E, X


def _run_local(u, beta, delta, n_therm, n_meas, n_or):
    masks = ws.checkerboard_masks(u.shape[1], u.shape[2], u.device)
    for _ in range(n_therm):
        u, _ = ws.local_sweep(u, beta, delta, masks, n_or)
    E = np.empty((n_meas, u.shape[0]))
    X = np.empty((n_meas, u.shape[0]))
    for i in range(n_meas):
        u, _ = ws.local_sweep(u, beta, delta, masks, n_or)
        if (i + 1) % 256 == 0:
            pcm.normalize_(u)
        E[i] = pcm.energy_density(u).cpu().numpy()
        X[i] = pcm.chi_samples(u).cpu().numpy()
    return u, E, X


def _uniform_2x2(beta, device, n_chunks=40, chunk=500_000):
    """Direct numerical integration on the 2x2 lattice: importance-free
    uniform sampling on (S^3)^4 with weights exp(-S).  No Markov chain."""
    rows = []
    for _ in range(n_chunks):
        u = pcm.random_config(chunk, 2, device)
        ls = pcm.link_sum(u)
        w = torch.exp(beta * ls - 8.0 * beta)   # log-shift: max ls = 8
        rows.append([w.sum().item(), (w * ls / 8.0).sum().item(),
                     (w * pcm.chi_samples(u)).sum().item(), (w * w).sum().item()])
        del u, ls, w
    S = np.array(rows)  # (n_chunks, 4)
    tot = S.sum(axis=0)
    ess = tot[0] ** 2 / tot[3]

    def jack(col):
        full = tot[col] / tot[0]
        loo = (tot[col] - S[:, col]) / (tot[0] - S[:, 0])
        return full, math.sqrt((n_chunks - 1) / n_chunks * ((loo - loo.mean()) ** 2).sum())

    (E, dE), (X, dX) = jack(1), jack(2)
    return E, dE, X, dX, ess


def test_2x2_exhaustive(device):
    beta = 0.9
    Eu, dEu, Xu, dXu, ess = _uniform_2x2(beta, device)
    cpu = "cpu"  # tiny tensors: chain samplers run faster on CPU (same code path)
    _, Ew, Xw = _run_wolff(pcm.random_config(64, 2, cpu), beta, 300, 3000, 1)
    Ew_m, Ew_e = _chain_stats(Ew)
    Xw_m, Xw_e = _chain_stats(Xw)
    _, El, Xl = _run_local(pcm.random_config(64, 2, cpu), beta, 0.9, 500, 6000, 1)
    El_m, El_e = _chain_stats(El)
    Xl_m, Xl_e = _chain_stats(Xl)

    def pull(a, ea, b, eb):
        return abs(a - b) / math.sqrt(ea * ea + eb * eb)

    pulls = {
        "E wolff-integ": pull(Ew_m, Ew_e, Eu, dEu),
        "E local-integ": pull(El_m, El_e, Eu, dEu),
        "E wolff-local": pull(Ew_m, Ew_e, El_m, El_e),
        "chi wolff-integ": pull(Xw_m, Xw_e, Xu, dXu),
        "chi local-integ": pull(Xl_m, Xl_e, Xu, dXu),
        "chi wolff-local": pull(Xw_m, Xw_e, Xl_m, Xl_e),
    }
    ok = all(p < 4.0 for p in pulls.values())
    check("2x2_wolff_vs_local_vs_integration", ok,
          f"beta={beta} integ(ESS={ess:.0f}): E={Eu:.6f}({dEu:.6f}) chi={Xu:.5f}({dXu:.5f}); "
          f"wolff: E={Ew_m:.6f}({Ew_e:.6f}) chi={Xw_m:.5f}({Xw_e:.5f}); "
          f"local: E={El_m:.6f}({El_e:.6f}) chi={Xl_m:.5f}({Xl_e:.5f}); "
          "pulls[sigma]: " + " ".join(f"{k}={v:.2f}" for k, v in pulls.items()))

    beta2 = 1.5
    _, Ew2, Xw2 = _run_wolff(pcm.random_config(64, 2, cpu), beta2, 500, 4000, 1)
    _, El2, Xl2 = _run_local(pcm.random_config(64, 2, cpu), beta2, 0.7, 800, 8000, 1)
    a, ea = _chain_stats(Ew2)
    b, eb = _chain_stats(El2)
    c, ec = _chain_stats(Xw2)
    d, ed = _chain_stats(Xl2)
    pE, pX = pull(a, ea, b, eb), pull(c, ec, d, ed)
    check("2x2_wolff_vs_local_beta1.5", pE < 4.0 and pX < 4.0,
          f"E: {a:.6f}({ea:.6f}) vs {b:.6f}({eb:.6f}) pull={pE:.2f}; "
          f"chi: {c:.5f}({ec:.5f}) vs {d:.5f}({ed:.5f}) pull={pX:.2f}")


def test_strong_coupling():
    cpu = "cpu"
    L, B = 8, 64
    beta = 0.2
    _, El, _ = _run_local(pcm.random_config(B, L, cpu), beta, 1.5, 800, 2500, 0)
    Em, Ee = _chain_stats(El)
    tgt = E_strong(beta)
    ok1 = abs(Em - tgt) < 4 * Ee + 5e-5
    check("strong_coupling_local_beta0.2", ok1,
          f"E={Em:.6f}({Ee:.6f}) vs series {tgt:.6f} "
          f"(diff={Em - tgt:+.2e}, pull={(Em - tgt) / Ee:+.2f})")
    beta = 0.4
    _, Ew, _ = _run_wolff(pcm.random_config(B, L, cpu), beta, 300, 1500, 5)
    Em, Ee = _chain_stats(Ew)
    tgt = E_strong(beta)
    ok2 = abs(Em - tgt) < 4 * Ee + 5e-5
    check("strong_coupling_wolff_beta0.4", ok2,
          f"E={Em:.6f}({Ee:.6f}) vs series {tgt:.6f} "
          f"(diff={Em - tgt:+.2e}, pull={(Em - tgt) / Ee:+.2f})")


def test_weak_coupling(device):
    L, B = 32, 16
    for beta, n_meas, tol_sys in ((4.0, 500, 8e-3), (6.0, 400, 3e-3)):
        u = pcm.cold_config(B, L, device)
        _, E, _ = _run_wolff(u, beta, 200, n_meas, 1)
        Em, Ee = _chain_stats(E)
        tgt = E_weak(beta)
        ok = abs(Em - tgt) < 4 * Ee + tol_sys
        check(f"weak_coupling_wolff_beta{beta}", ok,
              f"E={Em:.6f}({Ee:.6f}) vs 3-loop {tgt:.6f} "
              f"(diff={Em - tgt:+.2e}, tol_sys={tol_sys})")


# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    torch.manual_seed(20260813)
    np.random.seed(20260813)

    device = "cpu"
    if torch.cuda.is_available():
        try:
            from snf_xy.vram_gate import wait_for_vram
            gate_ok = wait_for_vram(min_free_mib=6144, poll_s=30, timeout_s=900)
        except Exception as e:
            print(f"[warn] vram gate unavailable ({e}); proceeding", flush=True)
            gate_ok = True
        if gate_ok:
            device = "cuda"
            total_mib = torch.cuda.get_device_properties(0).total_memory / 2**20
            torch.cuda.set_per_process_memory_fraction(min(1.0, 4096.0 / total_mib))
    print(f"device={device}", flush=True)

    test_encoding()
    test_retr_identity(device)
    test_roundtrip(device)
    test_reflection(device)
    test_cold_sanity(device)
    test_global_reflection_invariance(device)
    test_whole_lattice_cluster(device)
    test_2x2_exhaustive(device)
    test_strong_coupling()
    test_weak_coupling(device)

    n_bad = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_bad}/{len(RESULTS)} tests passed "
          f"in {time.time() - t0:.1f}s", flush=True)
    if device == "cuda":
        print(f"gpu_mem={pcm.gpu_mem_report()}", flush=True)
    print(f"peak_host_ram_mib={pcm.peak_host_ram_mib():.0f}", flush=True)
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
