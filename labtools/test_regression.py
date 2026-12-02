#!/usr/bin/env python3
r"""Regression tests pinning the numbers verified on 2026-08-13.

Every value asserted here was reproduced from stored data on the day this file
was written, against the implementation the project has adjudicated correct.
The point is not that these numbers are right in an absolute sense -- it is
that a future refactor cannot change them silently.

CPU only, seconds, host RAM well under 1 GB.  Nothing here writes anything and
nothing here imports a training or sampling driver.

Run either way:

    python -m pytest test_regression.py -q
    python test_regression.py

Fixtures live in ``labtools/fixtures/`` and were extracted by
``labtools/_make_fixtures.py`` from, respectively,
``xy_snf/configs_eta_v2/L128_snf_b1.12_c*.npz`` (the ``W`` member only) and
``E:\xy_snf_refs_20260812\ref_{localor,wolff}_L128_b1.12.npz`` (the small
per-(measurement, chain) atom columns only).  Tests whose fixture or whose
optional dependency is missing are skipped, not failed.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
XY = os.path.dirname(HERE)
FIX = os.path.join(HERE, "fixtures")
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import diagnostics as D  # noqa: E402

try:
    import pytest
except ImportError:                                     # pragma: no cover
    pytest = None


def _skip(reason):
    if pytest is not None:
        pytest.skip(reason, allow_module_level=False)
    raise _Skipped(reason)


class _Skipped(Exception):
    pass


def _fixture(name):
    p = os.path.join(FIX, name)
    if not os.path.exists(p):
        _skip("fixture missing: %s (run labtools/_make_fixtures.py)" % name)
    return p


def _close(a, b, rtol, what):
    assert abs(a - b) <= rtol * max(abs(b), 1e-300), \
        "%s: got %.17g, pinned %.17g, rel %.3e > %.3e" % (
            what, a, b, abs(a - b) / max(abs(b), 1e-300), rtol)


# =========================================================================== #
# 1.  PSIS k-hat: standard vs fixed-20% on the L=128 weight array
# =========================================================================== #
#
# Source stream: xy_snf/configs_eta_v2/L128_snf_b1.12_c000..c012.npz, the "v2"
# stream of transfer/reanalysis_varw_khat_20260813.py.  N = 100096.
# Pinned against transfer/reanalysis_20260813/stage34_snf_L128.json,
# streams/v2:  khat_std 0.7717404906048485 (M 950),
#              khat_20pct 1.5007397832218525 (M 20019),
#              ESS_frac 0.004139340336032198.
#
# Note on the last digits of the fixed20 value: this module and the legacy
# eta_channels.py body agree bit for bit at 1.500739783218374, while the JSON
# written by reanalysis_varw_khat_20260813.py stores 1.5007397832218525.  The
# 2.3e-12 relative gap comes from that script's slabbed b-grid reduction, not
# from any difference in the statistic.  Both are pinned; the cross-check is
# asserted only to 1e-9.
KHAT_STANDARD_L128_V2 = 0.7717404906048485
KHAT_FIXED20_L128_V2 = 1.500739783218374
KHAT_FIXED20_L128_V2_AS_PUBLISHED = 1.5007397832218525
ESS_FRAC_L128_V2 = 0.004139340336032198
N_L128_V2 = 100096
M_STANDARD_L128_V2 = 950
M_FIXED20_L128_V2 = 20019


def _logw_l128():
    with np.load(_fixture("L128_snf_b1.12_v2_W.npz")) as z:
        return -np.asarray(z["W"], dtype=np.float64)


def test_psis_khat_standard_vs_fixed20():
    import warnings
    lw = _logw_l128()
    assert lw.size == N_L128_V2, "fixture N changed: %d" % lw.size

    ks, ds = D.psis_khat(lw, "standard", return_details=True)
    assert ds["M_tail"] == M_STANDARD_L128_V2
    _close(ks, KHAT_STANDARD_L128_V2, 1e-12, "khat standard")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kf, df = D.psis_khat(lw, "fixed20", return_details=True)
    assert any(issubclass(w.category, UserWarning) for w in caught), \
        "fixed20 must warn at runtime that it is not a tail estimate"
    assert df["M_tail"] == M_FIXED20_L128_V2
    _close(kf, KHAT_FIXED20_L128_V2, 1e-12, "khat fixed20")
    _close(kf, KHAT_FIXED20_L128_V2_AS_PUBLISHED, 1e-9, "khat fixed20 vs JSON")

    # the adjudicated point: the two rules are not small perturbations of each
    # other, and the fixed-fraction value is the one that moves with the
    # fraction, which is what makes it a bulk diagnostic
    assert kf - ks > 0.7
    ladder = [D.gpd_fit_zhang_stephens(
        _tail_excess(lw, max(int(f * lw.size), 25))) for f in (0.01, 0.05, 0.10, 0.20)]
    assert all(b > a for a, b in zip(ladder, ladder[1:])), \
        "k-hat should climb monotonically with tail fraction: %r" % (ladder,)


def _tail_excess(logw, m):
    x = np.sort(np.exp(logw - logw.max()))
    m = min(max(m, 25), x.size - 1)
    return x[-m:] - x[-m - 1]


def test_psis_tail_length_rules():
    assert D.psis_tail_length(N_L128_V2, "standard") == M_STANDARD_L128_V2
    assert D.psis_tail_length(N_L128_V2, "fixed20") == M_FIXED20_L128_V2
    # standard rule crosses over from 20% to 3 sqrt(N) at N = 225
    assert D.psis_tail_length(225, "standard") == 45
    assert D.psis_tail_length(10 ** 6, "standard") == 3000


def test_ess_from_logw():
    lw = _logw_l128()
    _close(D.ess_from_logw(lw), ESS_FRAC_L128_V2, 1e-12, "ESS_frac")
    _close(D.ess_from_logw(lw, fraction=False),
           ESS_FRAC_L128_V2 * N_L128_V2, 1e-12, "ESS_abs")


# =========================================================================== #
# 2.  tau_int_gamma against a stored ref_chain_aware NPZ
# =========================================================================== #
#
# E:\xy_snf_refs_20260812\ref_wolff_L128_b1.12.{npz,json}: 160 measurements x
# 512 chains, 100 cluster flips per measurement.  The JSON's tau_int block was
# written by ref_chain_aware.tau_int_gamma, so this pins that convention.
TAU_WOLFF_L128 = {"energy": (5.30218044576118, 48),
                  "mag": (5.286519664963538, 47)}


def _wolff_series():
    with np.load(_fixture("ref_wolff_L128_b1.12_atoms.npz")) as z:
        nm, nc = int(z["n_meas"]), int(z["n_chains"])
        V = 128 * 128
        E = (-(z["Ax"] + z["Ay"]) / V).reshape(nm, nc)
        M = np.hypot(z["mx"], z["my"]).reshape(nm, nc)
    return E, M


def test_tau_int_gamma_matches_stored_reference():
    E, M = _wolff_series()
    for name, series in (("energy", E), ("mag", M)):
        tau, W = D.tau_int_gamma(series)
        pin_tau, pin_W = TAU_WOLFF_L128[name]
        assert W == pin_W, "%s window %d != %d" % (name, W, pin_W)
        _close(tau, pin_tau, 1e-12, "tau_int[%s]" % name)


def test_tau_int_gamma_recovers_a_known_ar1():
    """An AR(1) with phi = 0.8 has tau_int = (1+phi)/(2(1-phi)) = 4.5."""
    rng = np.random.default_rng(20260813)
    phi, n, nc = 0.8, 20000, 8
    x = np.empty((n, nc))
    x[0] = rng.standard_normal(nc)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + math.sqrt(1 - phi ** 2) * rng.standard_normal(nc)
    tau, _ = D.tau_int_gamma(x)
    assert abs(tau - 4.5) < 0.25, "AR(1) tau_int = %.3f, expected 4.5" % tau


# =========================================================================== #
# 3.  chain jackknife / bootstrap against the stored reference errors
# =========================================================================== #
#
# E:\xy_snf_refs_20260812\ref_localor_L128_b1.12.json, central +
# err_chain_jackknife, produced by ref_chain_aware.error_estimates.
REF_LOCALOR_L128 = {
    "energy": (-1.4454870661014865, 1.6847420910129602e-05, 1e-12),
    "mag": (0.5632361476380463, 9.9812854405509e-05, 1e-12),
    "chi": (26.939922673315454, 0.13614936439125602, 1e-10),
    # cv is a difference of two large nearly equal numbers; the reference sums
    # over all N at once, this sums per chain first, so they agree only to
    # about single precision in the central value
    "cv": (0.9687650838892908, 0.003465152303649091, 1e-7),
}
BETA = 1.12


def _localor_chain_sums():
    with np.load(_fixture("ref_localor_L128_b1.12_atoms.npz")) as z:
        nm, nc = int(z["n_meas"]), int(z["n_chains"])
        link = (z["Ax"] + z["Ay"]).reshape(nm, nc)
        mag = np.hypot(z["mx"], z["my"]).reshape(nm, nc)
    cols = np.stack([link, mag, mag * mag, link * link], axis=-1)
    return cols.sum(axis=0), nm


_V128 = 128 * 128
_FUNCS = {
    "energy": lambda m: -m[0] / _V128,
    "mag": lambda m: m[1],
    "chi": lambda m: BETA * _V128 * (m[2] - m[1] * m[1]),
    "cv": lambda m: BETA ** 2 / _V128 * (m[3] - m[0] * m[0]),
}


def test_chain_jackknife_matches_stored_reference():
    S, nm = _localor_chain_sums()
    for name, (cen, err, rtol) in REF_LOCALOR_L128.items():
        c, e = D.chain_jackknife(S, nm, _FUNCS[name])
        _close(c, cen, rtol, "central[%s]" % name)
        _close(e, err, max(rtol, 1e-9), "err_chain_jackknife[%s]" % name)


def test_chain_bootstrap_agrees_with_jackknife():
    """Different resampling scheme, same resampling unit -> same error to a few
    percent.  The stored chain bootstrap for chi is 0.13195 against a jackknife
    of 0.13615, i.e. 3%."""
    S, nm = _localor_chain_sums()
    for name in ("energy", "mag", "chi"):
        _, ejk = D.chain_jackknife(S, nm, _FUNCS[name])
        _, ebs = D.chain_bootstrap(S, nm, _FUNCS[name], n_boot=200, seed=20260812)
        assert abs(ebs - ejk) / ejk < 0.15, \
            "%s: bootstrap %.4g vs jackknife %.4g" % (name, ebs, ejk)


def test_chain_jackknife_matches_su2_scan_helper():
    """su2/run_su2_scan.py:79 jackknife_chains is the same estimator on the
    same interface; it must give bit-comparable answers."""
    su2 = os.path.join(XY, "su2")
    if not os.path.exists(os.path.join(su2, "run_su2_scan.py")):
        _skip("su2/run_su2_scan.py not present")
    if su2 not in sys.path:
        sys.path.insert(0, su2)
    try:
        import run_su2_scan as R
    except Exception as exc:                            # pragma: no cover
        _skip("cannot import su2/run_su2_scan.py: %r" % exc)
    rng = np.random.default_rng(7)
    S = rng.normal(10.0, 1.0, size=(64, 3))
    f = lambda m: m[0] * m[1] - m[2] ** 2
    c1, e1 = D.chain_jackknife(S, 25, f)
    c2, e2 = R.jackknife_chains(S, 25, f)
    _close(c1, c2, 1e-14, "central vs su2.jackknife_chains")
    _close(e1, e2, 1e-14, "error vs su2.jackknife_chains")


# =========================================================================== #
# 4.  drift screen
# =========================================================================== #
#
# The Wolff L=128 reference is the project's worked example of a run that a
# chain jackknife cannot flag: the chains are independent, so the jackknife
# error is tiny, but every chain is still equilibrating in the same direction.
# Pinned so that a future change to the screen cannot quietly stop catching it.
def test_drift_check_flags_the_wolff_l128_reference():
    E, M = _wolff_series()
    de = D.drift_check(E)
    assert de["n_meas"] == 160 and de["n_chains"] == 512
    assert de["z_quarter"] > 1000, "z_quarter = %.1f" % de["z_quarter"]
    assert de["z_trend"] < -1000, "z_trend = %.1f" % de["z_trend"]
    _close(de["z_quarter"], 2256.5857285173, 1e-6, "z_quarter[energy]")
    _close(de["z_trend"], -2581.0420798164, 1e-6, "z_trend[energy]")
    dm = D.drift_check(M)
    _close(dm["z_quarter"], -401.5746867857, 1e-6, "z_quarter[mag]")
    _close(dm["z_trend"], 455.8894254788, 1e-6, "z_trend[mag]")


def test_drift_check_passes_a_stationary_ensemble():
    rng = np.random.default_rng(11)
    x = rng.standard_normal((200, 256))
    d = D.drift_check(x)
    assert abs(d["z_quarter"]) < 4 and abs(d["z_trend"]) < 4


# =========================================================================== #
# 5.  xi_second_moment against the two group implementations
# =========================================================================== #
def test_xi_second_moment_matches_pcm_implementations():
    cases = [(12.5, 3.1, 32), (400.0, 21.0, 128), (2.0, 1.999, 16)]
    got = [D.xi_second_moment(c, g, L) for c, g, L in cases]
    for (c, g, L), x in zip(cases, got):
        want = math.sqrt(max(c / g - 1.0, 0.0)) / (2.0 * math.sin(math.pi / L))
        _close(x, want, 1e-15, "xi closed form")

    su2 = os.path.join(XY, "su2")
    if su2 not in sys.path:
        sys.path.insert(0, su2)
    ok = 0
    try:
        import pcm
        for (c, g, L), x in zip(cases, got):
            _close(x, pcm.xi_2nd(c, g, L), 1e-15, "xi vs su2/pcm.xi_2nd")
        ok += 1
    except ImportError:                                 # pragma: no cover
        pass
    try:
        if XY not in sys.path:
            sys.path.insert(0, XY)
        from su3 import pcm3
        for (c, g, L), x in zip(cases, got):
            _close(x, pcm3.xi_second(c, g, L), 1e-15, "xi vs su3/pcm3.xi_second")
        ok += 1
    except ImportError:                                 # pragma: no cover
        pass
    if ok == 0:
        _skip("neither su2/pcm.py nor su3/pcm3.py importable")


# =========================================================================== #
# 6.  SU(2): Re Tr(U^dag V) = 2 u.v
# =========================================================================== #
def _su2_to_matrix():
    su2 = os.path.join(XY, "su2")
    if su2 not in sys.path:
        sys.path.insert(0, su2)
    try:
        import torch  # noqa: F401
    except ImportError:                                 # pragma: no cover
        _skip("torch not available")
    try:
        from tests_transport_su2 import to_matrix
    except Exception as exc:
        _skip("cannot import su2/tests_transport_su2.py: %r" % exc)
    return to_matrix


def test_su2_retr_identity():
    import torch
    to_matrix = _su2_to_matrix()
    g = torch.Generator().manual_seed(20260813)
    u = torch.randn(64, 4, generator=g, dtype=torch.float64)
    v = torch.randn(64, 4, generator=g, dtype=torch.float64)
    u = u / u.norm(dim=-1, keepdim=True)
    v = v / v.norm(dim=-1, keepdim=True)
    U, V = to_matrix(u), to_matrix(v)
    retr = torch.diagonal(U.mH @ V, dim1=-2, dim2=-1).sum(-1).real
    dot = 2.0 * (u * v).sum(-1)
    err = float((retr - dot).abs().max())
    assert err < 1e-13, "max|Re Tr(U^dag V) - 2 u.v| = %.3e" % err

    # the quaternion map really is into SU(2)
    assert float((torch.linalg.det(U) - 1.0).abs().max()) < 1e-13
    eye = torch.eye(2, dtype=U.dtype).expand_as(U)
    assert float((U.mH @ U - eye).abs().max()) < 1e-13


# =========================================================================== #
# 7.  SU(3): projection is idempotent and lands on det = 1
# =========================================================================== #
def _t3():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    su3 = os.path.join(XY, "su3")
    if su3 not in sys.path:
        sys.path.insert(0, su3)
    try:
        import torch  # noqa: F401
    except ImportError:                                 # pragma: no cover
        _skip("torch not available")
    try:
        import transport_su3 as t3
    except Exception as exc:
        _skip("cannot import su3/transport_su3.py: %r" % exc)
    return t3


def test_su3_projection_idempotent_and_unimodular():
    import torch
    t3 = _t3()
    torch.set_default_dtype(torch.float64)
    g = torch.Generator().manual_seed(4242)
    for N in (2, 3):
        U = t3.random_su((2, 4, 4), N, g)
        sigma = t3.staple_sum(U)
        Omega, _, _ = t3.su_polar(sigma)

        det = torch.linalg.det(Omega)
        assert float((det - 1.0).abs().max()) < 1e-11, \
            "SU(%d): max|det Omega - 1| = %.3e" % (N, float((det - 1).abs().max()))
        eye = torch.eye(N, dtype=Omega.dtype).expand_as(Omega)
        assert float((Omega.mH @ Omega - eye).abs().max()) < 1e-11

        Omega2, _, _ = t3.su_polar(Omega)
        err = float((Omega2 - Omega).abs().max())
        assert err < 1e-11, \
            "SU(%d): projection not idempotent, max|P(P(x)) - P(x)| = %.3e" \
            % (N, err)


# =========================================================================== #
# 8.  transport layers: inverse and log-Jacobian round trips
#     (imported from the existing test modules -- never edited)
# =========================================================================== #
def test_su2_transport_inverse_and_logjacobian():
    import torch
    su2 = os.path.join(XY, "su2")
    if su2 not in sys.path:
        sys.path.insert(0, su2)
    try:
        import tests_transport_su2 as T2
    except Exception as exc:
        _skip("cannot import su2/tests_transport_su2.py: %r" % exc)
    torch.set_default_dtype(torch.float64)
    u = T2.random_config(2, 4, "cpu", torch.Generator().manual_seed(20260813))
    worst_inv = worst_ldj = 0.0
    with torch.no_grad():
        for name, tr in T2.make_transports("cpu", 20260813):
            y, _, ldj_f = tr.forward(u.clone())
            back, _, ldj_b = tr.inverse(y.clone())
            worst_inv = max(worst_inv, float((back - u).abs().max()))
            worst_ldj = max(worst_ldj, float((ldj_f + ldj_b).abs().max()))
    assert worst_inv < 1e-11, "max|inverse(forward(u)) - u| = %.3e" % worst_inv
    assert worst_ldj < 1e-11, "max|logJ_fwd + logJ_inv| = %.3e" % worst_ldj


def test_su3_transport_inverse_and_logjacobian():
    import torch
    t3 = _t3()
    su3 = os.path.join(XY, "su3")
    try:
        import tests_transport_su3 as T3
    except Exception as exc:
        _skip("cannot import su3/tests_transport_su3.py: %r" % exc)
    torch.set_default_dtype(torch.float64)
    if not hasattr(t3, "make_layer_params"):
        _skip("transport_su3.make_layer_params not available")
    worst_inv = worst_ldj = 0.0
    with torch.no_grad():
        for N in (2, 3):
            params = t3.make_layer_params(N, seed=20260813)
            g = torch.Generator().manual_seed(20260813 + N)
            for parity in (0, 1):
                U = T3.bounded_config(N, 4, 2, parity, params, g)
                Y, ldj_f = t3.transport_forward(U, parity, params)
                back, ldj_b = t3.transport_inverse(Y, parity, params)
                worst_inv = max(worst_inv, float((back - U).abs().max()))
                worst_ldj = max(worst_ldj, float((ldj_f + ldj_b).abs().max()))
    assert worst_inv < 1e-9, "max|inverse(forward(U)) - U| = %.3e" % worst_inv
    assert worst_ldj < 1e-9, "max|logJ_fwd + logJ_inv| = %.3e" % worst_ldj


# =========================================================================== #
# 9.  the two live k-hat implementations still differ the way we recorded
# =========================================================================== #
def test_existing_khat_copies_still_disagree_as_documented():
    """Not a test of correctness -- a tripwire.  If someone fixes
    eta_channels.py or receptive_field_scaling.py, this fails and INVENTORY.md
    needs updating."""
    lw = _logw_l128()
    checked = 0
    for mod_dir, mod_name, expect in (
            (XY, "eta_channels", KHAT_FIXED20_L128_V2),
            (os.path.join(XY, "staging_next_experiments"),
             "receptive_field_scaling", KHAT_FIXED20_L128_V2)):
        p = os.path.join(mod_dir, mod_name + ".py")
        if not os.path.exists(p):
            continue
        src = open(p, encoding="utf-8").read()
        if "def psis_khat" not in src:
            continue
        lines = src.splitlines()
        start = next(i for i, ln in enumerate(lines)
                     if ln.startswith("def psis_khat"))
        end = start + 1
        while end < len(lines) and (not lines[end].strip()
                                    or lines[end][:1].isspace()):
            end += 1
        ns = {}
        exec("import math\nimport numpy as np\n"
             + "\n".join(lines[start:end]), ns)
        got = float(ns["psis_khat"](lw))
        _close(got, expect, 1e-12, "%s.psis_khat" % mod_name)
        checked += 1
    if checked == 0:
        _skip("neither legacy psis_khat copy found")
    ks = D.psis_khat(lw, "standard")
    assert abs(ks - KHAT_STANDARD_L128_V2) < 1e-12
    assert abs(ks - KHAT_FIXED20_L128_V2) > 0.7


# =========================================================================== #
# plain runner
# =========================================================================== #
def _main():
    tests = [(n, o) for n, o in sorted(globals().items())
             if n.startswith("test_") and callable(o)]
    npass = nfail = nskip = 0
    for name, fn in tests:
        try:
            fn()
        except _Skipped as exc:
            nskip += 1
            print("[SKIP] %-52s %s" % (name, exc))
        except AssertionError as exc:
            nfail += 1
            print("[FAIL] %-52s %s" % (name, exc))
        except Exception as exc:                        # pragma: no cover
            nfail += 1
            print("[ERR ] %-52s %r" % (name, exc))
        else:
            npass += 1
            print("[PASS] %s" % name)
    print("\n%d passed, %d failed, %d skipped" % (npass, nfail, nskip))
    return 1 if nfail else 0


if __name__ == "__main__":
    if pytest is not None:
        # under the plain runner _skip must raise, not call pytest.skip
        pytest = None
    sys.exit(_main())
