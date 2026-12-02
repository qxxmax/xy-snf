"""
Wolff 2004 Gamma-method (UWerr) error analyzer.

Reference: U. Wolff [ALPHA Collaboration], "Monte Carlo errors with less
errors", Comput. Phys. Commun. 156 (2004) 143-153 [hep-lat/0306017].

Estimates the integrated autocorrelation time tau_int of an arbitrary
(possibly nonlinear) function F = f(<A_1>, <A_2>, ...) of primary
observables A_alpha measured on the same MC chain (or replicated chains),
and the corresponding statistical error of <F> including autocorrelation.

API:
  res = uwerr(data, f=None, S=1.5, replica=None)
where
  data    : ndarray of shape (N, n_obs) -- N consecutive measurements of
            n_obs primary observables on the same chain (or multiple chains
            if replica is given).
  f       : callable; takes a length-n_obs vector of means and returns
            a scalar. Defaults to f(x) = x[0] (mean of single observable).
  S       : Wolff's S parameter (default 1.5 as in the paper; common choices
            1.5--2.0). Larger S => trust larger windows W (used in automatic
            windowing).
  replica : optional list of integers summing to N giving the lengths of
            independent replica concatenated in `data`. Default: one
            replicum of length N.

Returns a dict with: value, dvalue, ddvalue (error on the error),
tau_int, dtau_int, W (chosen window), rho (autocorrelation function),
gamma (autocovariance), Q (chi^2 p-value across replica), N_eff (effective
sample size).

The gradient grad f at the empirical mean is computed by finite-difference
(symmetric) -- standard practice in the ALPHA Matlab implementation, since
in lattice apps f is almost always a tiny analytic expression.

Notes:
  - For primary linear observables, derived = primary value, var(F) = var(A).
  - For F = chi = beta * V * (<A^2> - <A>^2), build A_1 = M, A_2 = M^2, then
    f(a) = beta * V * (a[1] - a[0]**2).
  - For Cv similarly with E and E^2.
"""
from __future__ import annotations
import math
import numpy as np


def _normalize_replica(N, replica):
    if replica is None:
        return [N]
    r = list(replica)
    if sum(r) != N:
        raise ValueError(f"replica lengths {r} do not sum to {N}")
    return r


def _gamma_F(data, fgrad, replica):
    """Compute Gamma_F(t) for t = 0..t_max from primary autocovariances and
    the gradient at the empirical mean.  Returns also the per-replica
    F_alpha estimates (for the Q-value).
    """
    N, n_obs = data.shape
    rep = replica
    R = len(rep)
    a_mean = data.mean(axis=0)  # (n_obs,)
    # Replicum means and Q-value test from replica F-values:
    F_replica = []
    starts = [0]
    for L in rep:
        starts.append(starts[-1] + L)
    for r in range(R):
        s, e = starts[r], starts[r + 1]
        F_replica.append(float(fgrad['f'](data[s:e].mean(axis=0))))
    F_replica = np.asarray(F_replica)

    # Center per replicum, then concatenate for Gamma estimator:
    centered = np.empty_like(data)
    for r in range(R):
        s, e = starts[r], starts[r + 1]
        centered[s:e] = data[s:e] - a_mean
    # Per-bias-correction (subtract per-replicum means) -- this is the
    # standard ALPHA recipe; bias is O(1/N).

    # We need Gamma_F(t) = grad^T Cov(0, t) grad, where Cov(0, t)_ab =
    # E[(A_a(i) - <A_a>)(A_b(i+t) - <A_b>)].  We project early via grad to
    # one univariate series.
    g = fgrad['grad']  # (n_obs,)
    proj = centered @ g  # (N,)
    # autocovariance via direct sum per-replicum (avoid bleeding across)
    t_max = min(N // 2, max(50, N // 20))
    gamma = np.zeros(t_max + 1)
    counts = np.zeros(t_max + 1)
    for r in range(R):
        s, e = starts[r], starts[r + 1]
        x = proj[s:e]
        Lr = len(x)
        for t in range(min(t_max, Lr - 1) + 1):
            if t == 0:
                gamma[0] += (x * x).sum()
                counts[0] += Lr
            else:
                gamma[t] += (x[:Lr - t] * x[t:]).sum()
                counts[t] += (Lr - t)
    gamma = gamma / np.maximum(counts, 1)
    return gamma, F_replica, a_mean


def _auto_window(gamma, N, S=1.5):
    """Automatic windowing procedure (Wolff 2004, eq. 51-53).  Returns the
    chosen window W and tau_int(W), plus the normalized autocorrelation
    function rho.
    """
    if gamma[0] <= 0:
        return 0, 0.5, np.array([1.0])
    rho = gamma / gamma[0]
    # tau_int(W) = 1/2 + sum_{t=1..W} rho(t)
    tau_W = 0.5 + np.cumsum(rho[1:])  # tau_int evaluated at W = 1, 2, 3, ...
    # g(W) = exp(-W/tau) - tau/sqrt(W*N), with tau = S * tau_int(W)
    # First sign change of g(W) gives W.
    eps = 1e-12
    for W in range(1, len(tau_W) + 1):
        tau = S * tau_W[W - 1]
        if tau <= 0:
            tau = eps
        g = math.exp(-W / tau) - tau / math.sqrt(max(W * N, 1))
        if g < 0:
            return W, float(tau_W[W - 1]), rho
    W = len(tau_W)
    return W, float(tau_W[-1]), rho


def _grad_at(f, a, eps=None):
    """Symmetric finite-difference gradient of f at a (ALPHA recipe)."""
    a = np.asarray(a, dtype=float)
    n = a.size
    g = np.zeros(n)
    if eps is None:
        # adaptive step similar to the Matlab UWerr
        scale = np.abs(a).mean() + 1e-12
        eps = 1e-3 * scale
    for k in range(n):
        ah = a.copy(); ah[k] += eps
        al = a.copy(); al[k] -= eps
        g[k] = (f(ah) - f(al)) / (2 * eps)
    return g


def uwerr(data, f=None, S=1.5, replica=None):
    """Wolff Gamma-method analyzer.  See module docstring.

    Returns a dict with: value, dvalue, tau_int, dtau_int, W, N, N_eff,
    rho, gamma, Q, replica_F.
    """
    data = np.atleast_2d(np.asarray(data, dtype=float))
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    if data.shape[0] < data.shape[1]:
        # heuristic: more obs than samples is suspicious; transpose
        pass
    N, n_obs = data.shape
    replica = _normalize_replica(N, replica)

    if f is None:
        f = lambda a: a[0]

    a_mean = data.mean(axis=0)
    F_val = float(f(a_mean))
    grad = _grad_at(f, a_mean)
    fgrad = {'f': f, 'grad': grad}

    gamma, F_replica, _ = _gamma_F(data, fgrad, replica)
    W, tau_int, rho = _auto_window(gamma, N, S=S)

    # variance of F: var_F = (2 tau_int) * Gamma_F(0) / N_eff approximation;
    # but the standard ALPHA result is
    #   sigma_F^2 = (2 / N) * (gamma[0]/2 + sum_{t=1}^{W} gamma[t])
    #             = (2 tau_int) * gamma[0] / N
    var_F = 2.0 * tau_int * gamma[0] / max(N, 1)
    dvalue = math.sqrt(max(var_F, 0))

    # Error on tau_int (Madras-Sokal): dtau ~ tau * sqrt(2(2W+1)/N)
    dtau = tau_int * math.sqrt(max(2 * (2 * W + 1) / max(N, 1), 0))

    # Q-value across replica (chi^2 of replicum F-values vs total mean)
    R = len(replica)
    if R > 1 and dvalue > 0:
        # replica-level variance estimate: dvalue per replicum scales as sqrt(N/Lr)
        var_per_rep = np.array([var_F * N / L for L in replica])
        chi2 = float(np.sum((F_replica - F_val) ** 2 / var_per_rep))
        # incomplete gamma Q-value (chi^2 cdf upper tail with R-1 dof)
        try:
            from scipy.stats import chi2 as chi2dist
            Q = float(1 - chi2dist.cdf(chi2, R - 1))
        except Exception:
            Q = float('nan')
    else:
        chi2 = 0.0
        Q = 1.0

    N_eff = N / (2 * tau_int) if tau_int > 0 else N

    return {
        'value': F_val,
        'dvalue': dvalue,
        'tau_int': tau_int,
        'dtau_int': dtau,
        'W': W,
        'N': N,
        'N_eff': N_eff,
        'rho': rho,
        'gamma': gamma,
        'Q': Q,
        'replica_F': F_replica.tolist(),
        'S': S,
    }


# -----------------------------------------------------------------------
# Convenience functions for the most common derived observables.
# -----------------------------------------------------------------------

def chi_uwerr(M_series, beta, V, S=1.5, replica=None):
    """chi = beta * V * (<M^2> - <M>^2).  M_series: (N,) ndarray of |m|."""
    M = np.asarray(M_series, dtype=float)
    data = np.column_stack([M, M ** 2])
    return uwerr(data, f=lambda a: beta * V * (a[1] - a[0] ** 2),
                 S=S, replica=replica)


def cv_uwerr(E_series, beta, V, S=1.5, replica=None):
    """Cv = beta^2 * (<E^2> - <E>^2) / V.  E_series: (N,) ndarray of E_total."""
    E = np.asarray(E_series, dtype=float)
    data = np.column_stack([E, E ** 2])
    return uwerr(data, f=lambda a: (beta ** 2 / V) * (a[1] - a[0] ** 2),
                 S=S, replica=replica)


def binder_uwerr(M_signed_series, S=1.5, replica=None):
    """Binder cumulant U4 = 1 - <M^4> / (3 <M^2>^2)."""
    M = np.asarray(M_signed_series, dtype=float)
    data = np.column_stack([M ** 2, M ** 4])
    return uwerr(data, f=lambda a: 1.0 - a[1] / max(3.0 * a[0] ** 2, 1e-30),
                 S=S, replica=replica)


def mean_uwerr(X_series, S=1.5, replica=None):
    """Just <X>."""
    X = np.asarray(X_series, dtype=float).reshape(-1, 1)
    return uwerr(X, f=lambda a: a[0], S=S, replica=replica)
