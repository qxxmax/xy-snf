#!/usr/bin/env python3
"""Replica-aware tau_int reanalysis of the saved continuous-chain series.

Primary estimator is unchanged from snf_xy.uwerr: the Gamma-method with all
lag pairs taken inside a single chain,

    Gamma(t) = sum_r sum_i (x_{r,i}-xbar)(x_{r,i+t}-xbar) / sum_r (N_r - t),

followed by Wolff's automatic window.  This script adds what the production
run discarded:

  * delete-one-chain jackknife error on tau_int (resampling whole chains)
    alongside the Madras-Sokal analytic error;
  * the replica Q-value, i.e. the chi^2 consistency test across chains, which
    is the drift / incomplete-thermalization diagnostic;
  * a first-half vs second-half drift check;
  * the distribution of the 64 single-chain tau_int estimates, reported as a
    sensitivity check only.

The Gamma sum is evaluated by FFT here; equivalence with the reference
implementation in snf_xy.uwerr is asserted at startup.
"""
from __future__ import annotations
import argparse, json, math, os
import numpy as np

from snf_xy.uwerr import _auto_window, _grad_at, uwerr


def _gamma_replica(proj, t_max):
    """Gamma(t), t=0..t_max, from equal-length chains proj of shape (R, Npc).

    proj must already be centred on the global mean.  Reproduces the loop in
    snf_xy.uwerr._gamma_F exactly, including the sum_r (N_r - t) denominator
    and the zero padding above the per-chain length.
    """
    R, Npc = proj.shape
    tm = min(t_max, Npc - 1)
    nfft = 1 << int(math.ceil(math.log2(2 * Npc)))
    F = np.fft.rfft(proj, n=nfft, axis=1)
    ac = np.fft.irfft(F * np.conj(F), n=nfft, axis=1)[:, :tm + 1]
    gamma = np.zeros(t_max + 1)
    counts = np.zeros(t_max + 1)
    gamma[:tm + 1] = ac.sum(axis=0)
    counts[:tm + 1] = R * (Npc - np.arange(tm + 1))
    return gamma / np.maximum(counts, 1.0)


def tau_gamma(series, f=None, S=1.5):
    """Gamma-method on a list of primary observables, each (R, Npc).

    f maps the vector of primary means to the derived quantity; default is the
    mean of the first observable.
    """
    if f is None:
        f = lambda a: a[0]
    R, Npc = series[0].shape
    N = R * Npc
    a_mean = np.array([s.mean() for s in series], dtype=float)
    grad = _grad_at(f, a_mean)
    proj = np.zeros((R, Npc), dtype=float)
    for g, s, m in zip(grad, series, a_mean):
        proj += g * (s - m)
    t_max = min(N // 2, max(50, N // 20))
    gamma = _gamma_replica(proj, t_max)
    W, tau, _ = _auto_window(gamma, N, S=S)
    var_F = 2.0 * tau * gamma[0] / max(N, 1)
    return {
        'value': float(f(a_mean)),
        'dvalue': math.sqrt(max(var_F, 0.0)),
        'tau_int': float(tau),
        'W': int(W),
        'N': int(N),
        'dtau_madras_sokal': float(tau * math.sqrt(2 * (2 * W + 1) / max(N, 1))),
    }


def analyse(series, f=None, S=1.5, jackknife=True):
    """Full replica-aware analysis of one observable on one arm."""
    R = series[0].shape[0]
    full = tau_gamma(series, f=f, S=S)

    if jackknife:
        taus = np.empty(R)
        for r in range(R):
            keep = [np.delete(s, r, axis=0) for s in series]
            taus[r] = tau_gamma(keep, f=f, S=S)['tau_int']
        tau_bar = float(taus.mean())
        dtau_jack = math.sqrt((R - 1) / R * float(((taus - tau_bar) ** 2).sum()))
        full['dtau_jackknife'] = dtau_jack
        full['tau_jack_mean'] = tau_bar
        # first-order jackknife bias correction, reported but not applied
        full['tau_jack_bias'] = (R - 1) * (tau_bar - full['tau_int'])

    single = np.empty(R)
    capped = 0
    for r in range(R):
        one = [s[r:r + 1] for s in series]
        res = tau_gamma(one, f=f, S=S)
        single[r] = res['tau_int']
        Npc = series[0].shape[1]
        if res['W'] >= min(Npc // 2, max(50, Npc // 20)):
            capped += 1
    full['single_chain'] = {
        'mean': float(single.mean()),
        'std': float(single.std(ddof=1)),
        'sem': float(single.std(ddof=1) / math.sqrt(R)),
        'median': float(np.median(single)),
        'q25': float(np.percentile(single, 25)),
        'q75': float(np.percentile(single, 75)),
        'min': float(single.min()),
        'max': float(single.max()),
        'n_window_capped': int(capped),
        'values': single.tolist(),
    }
    return full


def burn_scan(series, f=None, burns=(0, 100, 300), S=1.5):
    """Stability of the mean and of tau_int against discarding a burn-in.

    The IMH chains are initialised from a flow proposal rather than from the
    target, so they carry a relaxation transient of order 1/acceptance saves.
    A transient is monotone and inflates tau_int; sensitivity to the discard
    is therefore the thermalisation diagnostic.
    """
    out = {}
    for b in burns:
        if series[0].shape[1] - b < 200:
            continue
        cut = [s[:, b:] for s in series]
        r = tau_gamma(cut, f=f, S=S)
        out[str(b)] = {'tau_int': r['tau_int'], 'value': r['value'],
                       'dvalue': r['dvalue'], 'W': r['W']}
    return out


def drift_check(x):
    """Half-vs-half drift of the mean, in units of the chain-level error."""
    R, Npc = x.shape
    h = Npc // 2
    per_chain = x[:, :h].mean(axis=1) - x[:, h:2 * h].mean(axis=1)
    d = float(per_chain.mean())
    sd = float(per_chain.std(ddof=1) / math.sqrt(R))
    return {'delta': d, 'err': sd, 'nsigma': abs(d) / sd if sd > 0 else float('nan')}


def verify_against_uwerr(E, tol=1e-10):
    """The FFT Gamma sum must reproduce snf_xy.uwerr on the same data."""
    R, Npc = E.shape
    ref = uwerr(E.reshape(-1, 1), replica=[Npc] * R)
    got = tau_gamma([E])
    for k in ('tau_int', 'value'):
        if abs(ref[k] - got[k]) > tol * max(1.0, abs(ref[k])):
            raise AssertionError(f"FFT Gamma disagrees with uwerr on {k}: "
                                 f"{got[k]!r} vs {ref[k]!r}")
    if ref['W'] != got['W']:
        raise AssertionError(f"window mismatch: {got['W']} vs {ref['W']}")
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--L', type=int, nargs='+', default=[16, 32, 64, 128])
    ap.add_argument('--series_tmpl', default='tau_int_series_L{L}.npz')
    ap.add_argument('--S', type=float, default=1.5)
    ap.add_argument('--no_jackknife', action='store_true')
    ap.add_argument('--burn', type=int, nargs='+', default=[0, 100, 300])
    ap.add_argument('--out', default='tau_int_reanalysis.json')
    args = ap.parse_args()

    results = {}
    for L in args.L:
        path = args.series_tmpl.format(L=L)
        if not os.path.exists(path):
            print(f"L={L}: {path} missing, skipped", flush=True)
            continue
        z = np.load(path)
        beta = float(z['beta_tar'])
        V = L * L
        present = {a: (Ek, Mk) for a, (Ek, Mk) in
                   (('local', ('E_loc', 'M_loc')),
                    ('snf_imh', ('E_snf', 'M_snf')),
                    ('ne_imh', ('E_ne', 'M_ne'))) if Ek in z.files}
        if not present:
            print(f"L={L}: {path} holds no known arm, skipped", flush=True)
            continue
        first = z[next(iter(present.values()))[0]]
        print(f"\n=== L={L}  beta={beta:.4f}  chains={first.shape[0]}"
              f" x {first.shape[1]}  arms={list(present)} ===", flush=True)

        ref = verify_against_uwerr(first)
        print(f"  FFT Gamma matches snf_xy.uwerr (tau={ref['tau_int']:.4f}, "
              f"W={ref['W']})", flush=True)

        entry = {'L': L, 'beta_tar': beta}
        for arm, (Ek, Mk) in present.items():
            E, M = z[Ek], z[Mk]
            R, Npc = E.shape
            rep = [Npc] * R
            obs = {
                'energy': analyse([E], jackknife=not args.no_jackknife, S=args.S),
                'mag': analyse([M], jackknife=not args.no_jackknife, S=args.S),
                'chi': analyse([M, M ** 2],
                               f=lambda a: beta * V * (a[1] - a[0] ** 2),
                               jackknife=not args.no_jackknife, S=args.S),
            }
            obs['energy']['Q_replica'] = uwerr(E.reshape(-1, 1), replica=rep)['Q']
            obs['mag']['Q_replica'] = uwerr(M.reshape(-1, 1), replica=rep)['Q']
            obs['energy']['drift_half'] = drift_check(E)
            obs['mag']['drift_half'] = drift_check(M)
            obs['energy']['burn_scan'] = burn_scan([E], burns=args.burn, S=args.S)
            obs['mag']['burn_scan'] = burn_scan([M], burns=args.burn, S=args.S)
            entry[arm] = obs

            for name, o in obs.items():
                sc = o['single_chain']
                jk = o.get('dtau_jackknife', float('nan'))
                print(f"  {arm:8s} {name:6s} tau={o['tau_int']:8.3f} "
                      f"+-{jk:6.3f}(jack) +-{o['dtau_madras_sokal']:6.3f}(MS)  "
                      f"W={o['W']:4d}  single: med={sc['median']:.3f} "
                      f"[{sc['q25']:.3f},{sc['q75']:.3f}] "
                      f"mean={sc['mean']:.3f}+-{sc['sem']:.3f} "
                      f"capped={sc['n_window_capped']}/{R}", flush=True)
            for name in ('energy', 'mag'):
                d = obs[name]['drift_half']
                bs = obs[name]['burn_scan']
                bt = '  '.join(f"b{b}:tau={v['tau_int']:.3f}"
                               for b, v in bs.items())
                print(f"  {arm:8s} {name:6s} Q_replica={obs[name]['Q_replica']:.3f}"
                      f"  half-drift={d['nsigma']:.2f} sigma  {bt}", flush=True)

        results[str(L)] = entry
        with open(args.out, 'w') as fh:
            json.dump(results, fh, indent=2)
        print(f"  -> {args.out}", flush=True)


if __name__ == '__main__':
    main()
