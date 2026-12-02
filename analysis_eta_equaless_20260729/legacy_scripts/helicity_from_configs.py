"""Spin stiffness / helicity modulus from saved configs at beta=1.12.

Helicity modulus (per site), one direction (Teitel-Jayaprakash; same as ToelUl
compute_spin_stiffness):
    Upsilon = (1/V) [ J <sum_x cos(dtheta)>  -  (J^2/T) <(sum_x sin(dtheta))^2> ]
with reweighting weights w = exp(-W) for the SNF/NE samples.

At the BKT point the Kosterlitz-Nelson universal jump gives
    Upsilon(T_BKT^-) = 2 T_BKT / pi .
So if beta=1.12 is T_BKT, Upsilon(L) should approach 2T/pi = 0.568 as L grows.
"""
import json
import numpy as np

BETA = 1.12
T = 1.0 / BETA
J = 1.0
UNIV = 2 * T / np.pi
print(f"beta={BETA}  T={T:.4f}  universal 2T/pi = {UNIV:.4f}\n")


def helicity(theta_f16, W, batch=2000):
    """Reweighted helicity modulus from configs. theta: (N,L,L) float16."""
    N, L, _ = theta_f16.shape
    V = L * L
    # reweight weights (self-normalized)
    w = np.exp(-(W - W.min()))
    wn = w / w.sum()
    A = np.empty(N, np.float64)   # sum_links cos(dtheta) per config
    B = np.empty(N, np.float64)   # sum_links sin(dtheta) per config
    for s in range(0, N, batch):
        th = theta_f16[s:s + batch].astype(np.float32)
        d = th - np.roll(th, -1, axis=1)        # x-direction nearest-neighbor diff
        A[s:s + batch] = np.cos(d).sum(axis=(1, 2))
        B[s:s + batch] = np.sin(d).sum(axis=(1, 2))
    meanA = float(np.sum(wn * A))
    meanB2 = float(np.sum(wn * B * B))
    ups = (J * meanA - (J * J / T) * meanB2) / V
    # jackknife error over 64 blocks of configs
    nb = 64; bs = N // nb
    Ab = A[:nb * bs].reshape(nb, bs); Bb = B[:nb * bs].reshape(nb, bs)
    wb = w[:nb * bs].reshape(nb, bs)
    vals = []
    for k in range(nb):
        sel = [i for i in range(nb) if i != k]
        ww = wb[sel].ravel(); ww = ww / ww.sum()
        mA = np.sum(ww * Ab[sel].ravel()); mB2 = np.sum(ww * (Bb[sel].ravel() ** 2))
        vals.append((J * mA - (J * J / T) * mB2) / V)
    err = float(np.sqrt((nb - 1) * np.var(vals)))
    return ups, err


for name in ['snf', 'ne']:
    print(f"=== {name.upper()} : Upsilon(L) at beta=1.12 (target {UNIV:.4f}) ===")
    for L in [16, 32, 64, 128]:
        f = f'configs_eta/L{L}_{name}_b1.12.npz'
        try:
            d = np.load(f)
        except Exception as e:
            print(f"  L={L}: missing ({e})"); continue
        ups, err = helicity(d['theta_f16'], d['W'])
        print(f"  L={L:>3}: Upsilon = {ups:.4f} +/- {err:.4f}   "
              f"(2T/pi={UNIV:.4f}, ratio {ups/UNIV:.3f})")
    print()
