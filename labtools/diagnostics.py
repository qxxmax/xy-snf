#!/usr/bin/env python3
r"""Audited, single-source implementations of the statistics this project has
re-implemented several times.

Nothing in here reads or writes any file in the repository, and nothing here
replaces an existing module: it is an additive reference implementation.  Every
function names, in its docstring, the existing file it was reconciled against,
and -- where two existing copies disagree numerically -- which one the project
has adjudicated correct and what the disagreement is.

Dependencies: numpy only.  ``torch`` is imported lazily inside the two helpers
that accept torch tensors, so importing this module never pulls in torch.

Contents
--------
psis_khat            PSIS Pareto shape diagnostic of an importance-weight tail
ess_from_logw        self-normalized effective sample size
tau_int_gamma        Wolff (2004) Gamma-method integrated autocorrelation time
chain_jackknife      delete-one-chain jackknife
chain_bootstrap      resample-whole-chains bootstrap
drift_check          early-vs-late and trend z-scores for a thermalization screen
xi_second_moment     second-moment correlation length from the two lowest momenta

Conventions used throughout
---------------------------
* ``logw`` means the *log* importance weight.  Everywhere in this project the
  stored quantity is the SNF work ``W`` and ``logw = -W``.
* Weights are always self-normalized; no function here assumes a normalizing
  constant is known.
* Autocorrelation times are returned in units of the measurement gap of the
  series that was passed in, never in sweeps, unless the caller converts.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

__all__ = [
    "psis_khat",
    "gpd_fit_zhang_stephens",
    "psis_tail_length",
    "ess_from_logw",
    "tau_int_gamma",
    "chain_jackknife",
    "chain_bootstrap",
    "drift_check",
    "xi_second_moment",
]


# --------------------------------------------------------------------------- #
# PSIS Pareto k-hat
# --------------------------------------------------------------------------- #
def gpd_fit_zhang_stephens(excess: np.ndarray, slab: int = 64) -> float:
    r"""Posterior-mean generalized-Pareto shape estimate (Zhang & Stephens 2009).

    ``excess`` are the tail order statistics minus the cutoff; only strictly
    positive entries are used.  The returned value carries the usual weakly
    informative shrinkage toward 1/2,

        khat = (n * k_post + 5) / (n + 10),

    i.e. a prior worth 10 pseudo-observations centred on k = 1/2.

    Reconciled against
        ``xy_snf/eta_channels.py`` lines 60-71,
        ``xy_snf_portable_20260811_v1/scripts/audit_xy_weight_tail_prefix.py``
        ``gpdfit`` lines 17-31, and
        ``transfer/reanalysis_varw_khat_20260813.py`` ``gpdfit_zhang_stephens``
        lines 178-200.
    All three agree exactly on this fit; they differ only in how many tail
    points they feed it (see :func:`psis_tail_length`).  The one cosmetic
    difference is that ``audit_xy_weight_tail_prefix.py`` normalizes the
    profile-likelihood weights with ``scipy.special.logsumexp`` while
    ``eta_channels.py`` subtracts the max and divides by the sum; those are
    algebraically identical and this implementation uses the scipy-free form so
    the module stays numpy-only.

    The b-grid is evaluated in slabs of ``slab`` rows so peak memory is
    O(slab * n) rather than O(m * n); with m ~ 30 + sqrt(n) and n of order 5e5
    (the 2.8M-sample equal-ESS stream at a 20% tail) the unslabbed form would
    need several GB.  ``reanalysis_varw_khat_20260813.py`` slabs for the same
    reason; the two agree to floating-point round-off.
    """
    y = np.asarray(excess, dtype=np.float64)
    y = np.sort(y[y > 0])
    n = y.size
    if n < 10:
        return float("nan")

    m = 30 + int(math.sqrt(n))
    b = 1.0 - np.sqrt(m / (np.arange(1, m + 1, dtype=np.float64) - 0.5))
    b /= 3.0 * y[int(n / 4 + 0.5) - 1]
    b += 1.0 / y[-1]

    k = np.empty(m, dtype=np.float64)
    for s in range(0, m, slab):
        e = min(s + slab, m)
        k[s:e] = np.log1p(-b[s:e, None] * y).mean(axis=1)

    ll = n * (np.log(-(b / k)) - k - 1.0)
    w = np.exp(ll - ll.max())
    w /= w.sum()
    b_post = float(np.sum(b * w))
    k_post = float(np.log1p(-b_post * y).mean())
    return float((n * k_post + 5.0) / (n + 10.0))


def psis_tail_length(n: int, tail_rule: str = "standard") -> int:
    r"""Number of largest importance ratios fed to the Pareto fit.

    ``tail_rule="standard"``  M = ceil(min(0.2 N, 3 sqrt(N))), clamped to
        [25, N-1].  This is the rule of Vehtari, Simpson, Gelman, Yao & Gabry
        (PSIS), and the rule this project has adjudicated correct.
    ``tail_rule="fixed20"``   M = max(int(0.2 N), 25), clamped to N-1.  A fixed
        20% of the sample.  See the warning in :func:`psis_khat`.

    Reconciled against
        standard: ``audit_xy_weight_tail_prefix.py:36-37`` and
                  ``reanalysis_varw_khat_20260813.py:259-260``
                  (also ``sector_analysis/sector_common.py:171``, which is the
                  same expression but clamps the lower bound to 5 instead of
                  25 -- irrelevant above N = 125, and this module uses 25);
        fixed20:  ``eta_channels.py:57`` and
                  ``staging_next_experiments/receptive_field_scaling.py:195``
                  (a verbatim copy of the eta_channels body).
    """
    n = int(n)
    if n < 2:
        raise ValueError("need at least 2 samples")
    if tail_rule == "standard":
        m = int(math.ceil(min(0.2 * n, 3.0 * math.sqrt(n))))
    elif tail_rule == "fixed20":
        m = max(int(n * 0.2), 25)
    else:
        raise ValueError(f"unknown tail_rule {tail_rule!r}")
    return int(min(max(m, 25), n - 1))


def psis_khat(weights, tail_rule: str = "standard", log_input: bool = True,
              return_details: bool = False):
    r"""Pareto shape diagnostic k-hat of an importance-weight tail.

    Parameters
    ----------
    weights
        Log importance weights by default (``log_input=True``).  In this
        project the stored array is the SNF work ``W`` and the log weight is
        ``-W``; pass ``-W``.  With ``log_input=False`` the array is treated as
        raw non-negative weights.
    tail_rule
        ``"standard"`` -- M = ceil(min(0.2 N, 3 sqrt(N))).  **Use this.**
        ``"fixed20"``  -- M = max(int(0.2 N), 25).

    Returns
    -------
    float, or ``(khat, details)`` if ``return_details``.

    WARNING about ``tail_rule="fixed20"``
    -------------------------------------
    A fixed 20% of the sample is not a tail estimate.  A Pareto fit to the
    largest fifth of the weights is dominated by the curvature of the *bulk*
    of the weight distribution, so the number it returns is a
    bulk-contamination diagnostic, not a tail index, and it does not converge
    to the true shape parameter as N grows.  It is retained only so that
    published ``eta_channels.py`` numbers can be reproduced.  Calling this
    function with ``tail_rule="fixed20"`` also emits a ``UserWarning`` at
    runtime.

    Adjudication
    ------------
    Both rules exist in the repository and disagree badly.  On the L=128
    beta=1.12 SNF stream in ``configs_eta_v2/L128_snf_b1.12_c*.npz``
    (N = 100096) the two give

        standard (M = 950)    khat = 0.7717
        fixed20  (M = 20019)  khat = 1.5007

    and the fixed-fraction value climbs monotonically with the fraction --
    0.772 (1%), 1.003 (5%), 1.184 (10%), 1.501 (20%) -- which is the signature
    of a bulk effect rather than a tail index.  The project adjudicated the
    standard rule correct; see
    ``transfer/VARW_KHAT_RESOLUTION_20260813.md`` and the per-stream numbers in
    ``transfer/reanalysis_20260813/stage34_snf_L128.json``.

    Reconciled against
        ``xy_snf_portable_20260811_v1/scripts/audit_xy_weight_tail_prefix.py``
        ``psis_khat`` lines 34-39 (standard rule; the adjudicated reference)
        and ``xy_snf/eta_channels.py:52-71`` (fixed20 rule).
    """
    x = np.asarray(weights, dtype=np.float64).ravel()
    if log_input:
        x = np.exp(x - x.max())
    else:
        if np.any(x < 0):
            raise ValueError("negative weights with log_input=False")
        mx = x.max()
        x = x / mx if mx > 0 else x
    x = np.sort(x)
    n = x.size

    if tail_rule == "fixed20":
        import warnings
        warnings.warn(
            "psis_khat(tail_rule='fixed20') fits a generalized Pareto to the "
            "largest 20% of the weights.  That is a bulk-contamination "
            "diagnostic, not a tail index, and it does not estimate the "
            "Pareto shape parameter.  Use tail_rule='standard' for any "
            "reliability claim; 'fixed20' is only for reproducing the legacy "
            "eta_channels.py numbers.",
            UserWarning, stacklevel=2)

    m = psis_tail_length(n, tail_rule)
    cutoff = x[-m - 1]
    khat = gpd_fit_zhang_stephens(x[-m:] - cutoff)
    if return_details:
        return khat, {"N": int(n), "M_tail": int(m),
                      "tail_fraction": m / n, "cutoff": float(cutoff),
                      "tail_rule": tail_rule}
    return khat


# --------------------------------------------------------------------------- #
# effective sample size
# --------------------------------------------------------------------------- #
def ess_from_logw(logw, fraction: bool = True) -> float:
    r"""Kish effective sample size of self-normalized importance weights.

        ESS = (sum_i w_i)^2 / sum_i w_i^2,      w_i = exp(logw_i - max logw)

    With ``fraction=True`` (the default, and the quantity every JSON in this
    project calls ``ESS_frac``) the result is divided by N.

    Reconciled against
        ``xy_snf/matrix_o2.py:61-64`` ``ess_from_W`` -- the copy the rest of
        the project was cloned from -- and the identical bodies in
        ``matrix_o2_v2.py:28-33``, ``eval_physics.py:79-80``,
        ``sample_and_save.py:62-64``, ``snf_xy/runners.py:166-167``
        (absolute, not divided by N), ``diag_prior_gap.py:19-22`` (torch, and
        shifts by ``W.min()`` rather than ``logw.max()`` -- algebraically the
        same shift), ``sun_demo/train_sun_demo.py:161-167`` and
        ``sector_analysis/sector_common.py:197-209``.
    All of these agree numerically.  The only trap is that
    ``snf_xy/runners.py`` returns the *absolute* ESS while everything else
    returns the fraction, and the two are written to JSON under names that do
    not always disambiguate them.
    """
    lw = np.asarray(logw, dtype=np.float64).ravel()
    if lw.size == 0:
        return float("nan")
    a = np.exp(lw - lw.max())
    ess = float(a.sum() ** 2 / np.dot(a, a))
    return ess / lw.size if fraction else ess


# --------------------------------------------------------------------------- #
# integrated autocorrelation time
# --------------------------------------------------------------------------- #
def tau_int_gamma(series, S: float = 1.5):
    r"""Wolff (2004) Gamma-method tau_int with automatic windowing.

    ``series`` is ``(n_meas,)`` or ``(n_meas, n_chains)``.  For a 2-D input the
    autocovariance is averaged over chains *before* windowing, which is the
    standard treatment for an ensemble of independent replicas.  The result is
    in units of the measurement gap of ``series``.

    Returns ``(tau_int, W)`` with ``W`` the chosen window.

    Convention
    ----------
    gamma(t) is the pair-average ``mean(xc[:n-t] * xc[t:])`` over time and
    chains, rho = gamma/gamma(0) with gamma(0) taken as the pooled variance,
    and the window is the first t > 1 satisfying both

        t > S * tau_int(t)                                (Sokal guard)
        exp(-t / (S tau_int(t))) - tau_int(t)/sqrt(t N) < 0   (Wolff g(W))

    with N = n_meas * n_chains.  tau_int is then re-summed to that window.

    Reconciled against
        ``xy_snf/ref_chain_aware.py:171-205`` ``tau_int_gamma`` -- matched
        line for line, including the Sokal guard and the placement of S.

    Known disagreements with the other copies in the repository
    -----------------------------------------------------------
    * ``snf_xy/uwerr.py:107-128`` ``_auto_window`` implements the same Wolff
      criterion but puts S in a different place in the second term: it tests
      ``exp(-W/(S tau)) - (S tau)/sqrt(W N) < 0``, whereas ref_chain_aware
      tests ``exp(-W/(S tau)) - tau/sqrt(W N) < 0``.  The factor S = 1.5 on the
      noise term makes uwerr.py close its window *earlier*, so for a slowly
      decaying rho it reports a smaller tau_int.  uwerr.py also has no Sokal
      guard.  Wolff's paper writes the noise term with tau_W (the exponential
      time, S/log((2t+1)/(2t-1)), which both files approximate by S*tau_int),
      so uwerr.py is closer to the letter of the paper and ref_chain_aware is
      the more conservative of the two; the project's reference numbers were
      produced with ref_chain_aware, so that is what is implemented here.
    * ``autocorr.py:41-66`` ``integrated_tau`` is not the Gamma method at all:
      it is Sokal windowing with ``W >= c * tau_int(W)``, c = 6, and it windows
      one chain at a time.  ``matrix_o2.py:86-105`` ``tau_int_from_series``,
      ``theory/gap_checks/toy_two_channel.py:14-24`` and
      ``theory/gap_checks/xy_cpu_small.py:79-89`` are the same c=6 Sokal
      estimator (the latter two are verbatim copies of matrix_o2's body).
      c = 6 with no noise term systematically returns a *larger* tau than the
      Wolff criterion on short series.
    * ``analysis_submission_closure_20260809/scripts/initial_ensemble_audit.py``
      lines 20-34 truncates the sum at the first non-positive rho, per chain,
      and reports the median over chains.  That is a third convention again;
      it has no window at all and biases low when rho has a long shallow tail.
    """
    x = np.asarray(series, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n, nc = x.shape
    if n < 8:
        return float("nan"), 0
    xc = x - x.mean(axis=0, keepdims=True)
    var = float((xc ** 2).mean())
    if var <= 0:
        return 0.5, 0

    wmax = n // 2
    gamma = np.empty(wmax + 1)
    for t in range(wmax + 1):
        gamma[t] = (xc[: n - t] * xc[t:]).mean()
    rho = gamma / var

    tau = 0.5
    W = wmax
    for t in range(1, wmax + 1):
        tau += rho[t]
        if tau <= 0.5:
            continue
        if S * tau / (t + 1e-12) < 1.0 and t > 1:
            if math.exp(-t / (S * tau)) - tau / math.sqrt(t * n * nc) < 0:
                W = t
                break
    tau = 0.5 + float(rho[1: W + 1].sum())
    return float(max(tau, 0.5)), int(W)


# --------------------------------------------------------------------------- #
# chain-preserving resampling
# --------------------------------------------------------------------------- #
def _as_chain_sums(per_chain_sums) -> np.ndarray:
    a = np.asarray(per_chain_sums, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError("per_chain_sums must be (n_chains,) or (n_chains, k)")
    return a


def chain_jackknife(per_chain_sums, n_per_chain: int,
                    func: Callable[[np.ndarray], float]):
    r"""Delete-one-chain jackknife.

    Parameters
    ----------
    per_chain_sums : (n_chains, k)
        For each independent chain, the *sum* over that chain's measurements of
        each of the k sufficient statistics.  Passing sums rather than samples
        is what makes this O(n_chains) instead of O(N).
    n_per_chain : int
        Number of measurements contributing to each chain's sum.  Chains are
        assumed equally long; that is how every reference ensemble in this
        project is generated.
    func : callable
        Maps a length-k vector of *means* to the scalar observable.

    Returns
    -------
    (central, err) with

        err^2 = (B-1)/B * sum_i (theta_(i) - mean_j theta_(j))^2.

    Why this and not an i.i.d. bootstrap
    ------------------------------------
    Chains are independent by construction, so deleting one is valid whatever
    the within-chain autocorrelation is.  The published L=16/32/64/128
    references were instead produced by flattening (n_meas, n_chains) and
    resampling i.i.d. -- ``eval_physics.py:123-131`` (``wolff_reference``),
    ``eval_physics.py:158-166`` (``local_reference_inline``) and
    ``fix_l128_reference.py:48-57`` (``local_reference``) all do
    ``raw = {k: np.concatenate(v)}`` followed by
    ``np.random.randint(0, N, N)``.  That underestimates the error whenever the
    measurement gap is short compared with tau_int, which it is: 2 cluster
    flips at L=16/32 and 20 sweeps at L=64/128, the latter being only 0.84 tau
    for |m| at L=128.  See the ``ref_chain_aware.py`` module docstring, lines
    4-30.

    Reconciled against
        ``xy_snf/ref_chain_aware.py:258-264`` (the adjudicated estimator) and
        ``su2/run_su2_scan.py:79-88`` ``jackknife_chains``, which uses exactly
        this formula and the same per-chain-sum interface.
        The same (B-1)/B algebra appears in ``eta_refit_v2.py:75-83``,
        ``eta_channels.py:126-127`` (via ``(NB-1)*np.var(jk)``, which is the
        ddof=0 variance and therefore identical),
        ``analysis_eta_equaless_20260729/scripts/xy_equaless_postprocess.py``
        lines 208-219, ``sun_demo/train_sun_demo.py:182-189`` and
        ``su3/run_su3_scan.py:37-46``.  All six agree on the formula; they
        differ only in the *resampling unit*, which is the thing to check --
        see the note in :func:`chain_bootstrap`.
    """
    S = _as_chain_sums(per_chain_sums)
    B = S.shape[0]
    if B < 2:
        raise ValueError("need at least 2 chains")
    tot = S.sum(axis=0)
    central = float(func(tot / (B * n_per_chain)))
    loo = np.array([float(func((tot - S[i]) / ((B - 1) * n_per_chain)))
                    for i in range(B)])
    err = math.sqrt((B - 1) / B * float(((loo - loo.mean()) ** 2).sum()))
    return central, err


def chain_bootstrap(per_chain_sums, n_per_chain: int,
                    func: Callable[[np.ndarray], float],
                    n_boot: int = 400, seed: int = 0):
    r"""Hierarchical bootstrap: resample whole chains with replacement.

    Same interface as :func:`chain_jackknife`.  Returns ``(central, err)`` with
    ``err`` the ``ddof=1`` standard deviation over ``n_boot`` replicates.  This
    is a cross-check on the jackknife that does not assume near-Gaussianity of
    the estimator.

    Reconciled against
        ``xy_snf/ref_chain_aware.py:266-272`` and
        ``su2/run_su2_scan.py:91-98`` ``bootstrap_chains``; both resample chain
        indices and take ``std(ddof=1)``.

    Resampling units and ddof in the rest of the repository
    -------------------------------------------------------
    The *formula* is uncontroversial; what varies is what gets resampled and
    whether the replicate spread uses ddof 0 or 1.

      unit = single flattened measurement, ddof = 0
        ``eval_physics.py:86-93``, ``sample_and_save.py:68-73``,
        ``fix_l128_reference.py:53-57``, ``snf_xy/runners.py:173-180``.
        These are the estimates behind the published reference error bars and
        they are the ones ``ref_chain_aware.py`` was written to replace.
      unit = contiguous block of a flattened stream, ddof = 0
        ``precise_eta.py:69-86`` (64 blocks).
      unit = contiguous block, ddof = 1
        ``staging_next_experiments/receptive_field_scaling.py:247-265``
        (moving-block, blk = 8 measurement batches),
        ``audit_xy_weight_tail_prefix.py:77-99`` (block size 128),
        ``sector_analysis/sector_common.py:265-275``.
      unit = multinomial over all samples, ddof = 1
        ``snf_chi_highstat.py:89-107``.
      unit = whole chain / lane, ddof = 1
        this function, ``ref_chain_aware.py``, ``su2/run_su2_scan.py``,
        ``sun_demo/train_sun_demo.py:170-179``.

    ddof=0 versus ddof=1 is a 1/(2 n_boot) relative shift -- 0.25% at
    n_boot = 200 -- so it is not what causes the discrepancies; the resampling
    unit is.
    """
    S = _as_chain_sums(per_chain_sums)
    B = S.shape[0]
    if B < 2:
        raise ValueError("need at least 2 chains")
    rng = np.random.default_rng(seed)
    tot = S.sum(axis=0)
    central = float(func(tot / (B * n_per_chain)))
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, B, B)
        vals[b] = func(S[pick].sum(axis=0) / (B * n_per_chain))
    return central, float(vals.std(ddof=1))


# --------------------------------------------------------------------------- #
# thermalization drift screen
# --------------------------------------------------------------------------- #
def drift_check(series_by_chain) -> dict:
    r"""Early-vs-late and trend z-scores for a residual-equilibration screen.

    ``series_by_chain`` is ``(n_meas, n_chains)``: the value of one observable
    at measurement index t in chain c.  The chain-averaged series m(t) is
    compared between its first and last quarter, and against a least-squares
    trend, in units of an error derived from the spread *across chains* at
    fixed t.

    Returns a dict with

        first_half, second_half   chain-averaged means of the two halves
        d_half, se_half, z_half   first-half minus second-half, and its z
        d_quarter, se_quarter,
        z_quarter                 first-quarter minus last-quarter, and its z
        slope, se_slope, z_trend  least-squares trend per measurement index
        se_slice                  mean single-time-slice error
        n_meas, n_chains

    Reading: |z_quarter| < 3 and |z_trend| < 3 means no detectable residual
    equilibration.  This screen is the one failure mode a delete-one-chain
    jackknife cannot see -- the chains are independent, so the jackknife error
    stays small even when every chain is biased the same way.

    Reconciled against
        ``C:\Users\mxq\Desktop\eft\output\transfer\drift_check_20260812.py``
        lines 51-71 -- matched exactly, including
        ``se = mean_t( std_c(arr[t]) / sqrt(n_chains) )``,
        ``se_half = se * sqrt(2/h)`` with ``h = n_meas // 2``,
        ``se_quarter = se * sqrt(2/q)`` with ``q = n_meas // 4``, the centred
        time axis ``t - (n_meas-1)/2`` and ``se_slope = se / sqrt(sum t^2)``.
        The reference script prints ``z_quarter`` and ``z_trend``; ``d_half``
        and ``se_half`` are computed there too but only the half-means are
        printed, so both are returned here.

    Note on a related screen elsewhere
        ``analysis_submission_closure_20260809/scripts/initial_ensemble_audit.py``
        also screens for equilibration but does it by tracking observables
        along a fresh chain rather than by looking for a trend in a stored
        production ensemble; it is not an alternative implementation of this
        statistic.
    """
    arr = np.asarray(series_by_chain, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("series_by_chain must be (n_meas, n_chains)")
    n_meas, n_chains = arr.shape
    if n_meas < 8 or n_chains < 2:
        raise ValueError("need n_meas >= 8 and n_chains >= 2")

    m_t = arr.mean(axis=1)
    se_t = arr.std(axis=1, ddof=1) / math.sqrt(n_chains)
    se = float(se_t.mean())

    h = n_meas // 2
    d_half = float(m_t[:h].mean() - m_t[h:].mean())
    se_half = se * math.sqrt(2.0 / h)

    q = n_meas // 4
    d_q = float(m_t[:q].mean() - m_t[-q:].mean())
    se_q = se * math.sqrt(2.0 / q)

    t = np.arange(n_meas) - (n_meas - 1) / 2.0
    tt = float((t * t).sum())
    slope = float((t * m_t).sum() / tt)
    se_slope = se / math.sqrt(tt)

    return {
        "n_meas": int(n_meas), "n_chains": int(n_chains),
        "first_half": float(m_t[:h].mean()),
        "second_half": float(m_t[h:].mean()),
        "se_slice": se,
        "d_half": d_half, "se_half": se_half,
        "z_half": d_half / se_half if se_half else float("nan"),
        "d_quarter": d_q, "se_quarter": se_q,
        "z_quarter": d_q / se_q if se_q else float("nan"),
        "slope": slope, "se_slope": se_slope,
        "z_trend": slope / se_slope if se_slope else float("nan"),
    }


# --------------------------------------------------------------------------- #
# second-moment correlation length
# --------------------------------------------------------------------------- #
def xi_second_moment(chi, g_pmin, L: int) -> float:
    r"""Second-moment correlation length from the two lowest lattice momenta.

        xi = sqrt(max(chi / G(p_min) - 1, 0)) / (2 sin(pi / L))

    with chi = G(0) the susceptibility and G(p_min) the propagator at
    |p| = 2 pi / L.  This is the Edwards-Ferreira-Goodman-Sokal form (their
    eq. 3.14).  ``chi`` and ``g_pmin`` must already be ensemble means; feeding
    per-configuration values would give a biased ratio.

    Reconciled against
        ``su2/pcm.py:159-163`` ``xi_2nd``, ``su3/pcm3.py:136-139``
        ``xi_second`` and ``sun_demo/train_sun_demo.py:461-463``
        ``xi_second``.  All three are character-for-character the same
        expression; there is no disagreement to adjudicate here.

    What does differ, and matters when comparing across groups
    ----------------------------------------------------------
    The *input* G(p_min) is direction-averaged in ``su2/pcm.py:144-156``
    (``gmin_samples`` averages the x- and y-momentum channels, ``0.5*(g1+g2)``)
    and the SU(3) path in ``su3/pcm3.py`` likewise halves its ``f1``
    (``pcm3.py:130``), so the two are consistent -- but any new caller that
    passes a single-direction G(p_min) will get a xi that is wrong by the
    difference between the two channels, which is not small at finite L.
    """
    r = float(chi) / float(g_pmin) - 1.0
    return math.sqrt(max(r, 0.0)) / (2.0 * math.sin(math.pi / int(L)))


# --------------------------------------------------------------------------- #
# convenience: observables from the chain-aware reference atom convention
# --------------------------------------------------------------------------- #
OBS_NAMES = ("energy", "mag", "chi", "cv", "vortex", "upsilon")


def obs_from_atom_means(mu, beta: float, V: int) -> dict:
    r"""Observables from the six per-configuration atoms of ``ref_chain_aware``.

    ``mu`` is the mean of ``[link, |m|, |m|^2, link^2, n_vortex, Bx^2+By^2]``
    where ``link = sum_x (cos dx + cos dy)`` so that ``E_tot = -link``.

        energy  = -<link> / V
        mag     = <|m|>
        chi     = beta V (<|m|^2> - <|m|>^2)
        cv      = beta^2 (<link^2> - <link>^2) / V
        vortex  = <n_vortex> / V
        upsilon = 0.5 (<link>/V - beta <Bx^2 + By^2>/V)

    Reconciled against
        ``xy_snf/ref_chain_aware.py:143-158`` ``obs_from_means``, which in turn
        states that it matches ``eval_physics._combine_obs``
        (``eval_physics.py:38-52``).  Checked here: energy, mag, chi and cv do
        agree between the two.

    Two conventions that do NOT agree across the repository
    -------------------------------------------------------
    * vortex density.  ``snf_xy/physics.py:94-109`` ``vortex_density`` returns
      ``|winding|.sum() / V``, i.e. a charge-weighted density, whereas
      ``ref_chain_aware.py:121`` and
      ``staging_next_experiments/receptive_field_scaling.py:226`` return
      ``(winding != 0).sum() / V``, i.e. the fraction of plaquettes carrying
      any charge.  They coincide only if no plaquette ever has |q| >= 2.  Every
      SNF/NE number in ``eval_physics_L*.json`` uses the charge-weighted form;
      every number in ``E:\xy_snf_refs_20260812\*.json`` uses the indicator
      form.  Comparing the two as if they were the same observable is a
      provenance error waiting to happen.
    * helicity modulus.  This function's ``upsilon`` averages the x and y
      channels.  ``snf_xy/physics.py:81-91`` ``helicity_modulus`` and
      ``eta_channels.py:119-123`` use the x channel only.  Those agree in
      expectation but the single-channel estimator has about sqrt(2) times the
      variance, which propagates straight into the Weber-Minnhagen chi^2/dof
      that ``eta_channels.py`` reports.
    """
    link, M, M2, L2, nv, B2 = (float(v) for v in mu)
    return {
        "energy": -link / V,
        "mag": M,
        "chi": beta * V * (M2 - M * M),
        "cv": beta ** 2 / V * (L2 - link * link),
        "vortex": nv / V,
        "upsilon": 0.5 * (link / V - beta * B2 / V),
    }


def atoms_from_reference_npz(z, dtype=np.float64) -> np.ndarray:
    r"""Build the six-column atom matrix from a ``ref_chain_aware`` NPZ mapping.

    ``z`` is anything indexable by the member names ``Ax, Ay, mx, my`` and
    optionally ``Bx, By, nvort`` (an open ``np.load`` handle works).  Missing
    ``nvort`` / ``Bx`` / ``By`` are filled with zeros, which leaves the
    ``vortex`` and ``upsilon`` columns meaningless but keeps ``energy``,
    ``mag``, ``chi`` and ``cv`` exact -- useful for a slimmed fixture.

    Reconciled against ``xy_snf/ref_chain_aware.py:129-140``
    ``atoms_from_raw``.
    """
    def get(name):
        try:
            v = z[name]
        except (KeyError, IndexError):
            return None
        return np.asarray(v, dtype=dtype)

    Ax, Ay = get("Ax"), get("Ay")
    if Ax is None or Ay is None:
        raise KeyError("Ax and Ay are required")
    link = Ax + Ay
    mx, my = get("mx"), get("my")
    M = np.hypot(mx, my)
    nv = get("nvort")
    Bx, By = get("Bx"), get("By")
    zeros = np.zeros_like(link)
    B2 = (Bx ** 2 + By ** 2) if (Bx is not None and By is not None) else zeros
    return np.column_stack([link, M, M * M, link * link,
                            nv if nv is not None else zeros, B2])
