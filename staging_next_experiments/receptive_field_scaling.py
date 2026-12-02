#!/usr/bin/env python3
r"""Receptive-field scaling of the SNF work variance at criticality
(bt=1.12, g=0.10, n_step=64, production hyperparameters).

PURPOSE (ledger row G6)
    The audited production SNF has var(W) ~ V^1.404(32) at beta=1.12 while the
    matched NE-MCMC baseline has V^1.182(6); the transport's work variance
    grows FASTER with volume than the baseline's.  Hypothesis: the transport
    is local (shells NN1,NN4, radius sqrt(5), 2 smearing passes) with
    V-independent shared parameters, so at criticality (xi ~ L) it captures a
    shrinking fraction of the relevant correlations as L grows.
    PREDICTION: enlarging the receptive field lowers the exponent.  Two
    independent enlargement mechanisms are tested; if only one helps, that is
    reported as such.

DESIGN (warm-start continuation; adopted after measuring today's contention)
    A cost probe (_probe_cost_tmp.json, 2026-08-13) measured ~4x July wall
    times (>=10 concurrent GPU processes) and >3 GB single-chunk training
    peaks, making the naive design (fresh 25-era trainings, L up to 96,
    ~15 h July-speed) infeasible.  Instead every trained arm CONTINUES from
    the SAME audited production checkpoint with an IDENTICAL additional
    optimization budget, so architecture is the only difference between arms:

    base   NN1,NN4        sm=2  measure-only production ckpts, L in
                                {32,48,64,96}  (the audited models)
    ext2x  NN1,NN4        sm=2  production + EXT_ERAS more eras, architecture
                                unchanged, L in {48,64}: pure-optimization
                                CONTROL (competing explanation (i))
    sh4    NN1,NN4,NN5,   sm=2  production ckpt warm-start + EXT_ERAS eras,
           NN5,NN6              L in {32,48,64}: NN1/NN4 rho copied exactly
                                (caps halve, raw rescaled tanh->2tanh), new
                                shells at the production near-zero init;
                                radius sqrt(5)->sqrt(13), 12->24 neighbours
    pass4  NN1,NN4        sm=4  production ckpt warm-start + EXT_ERAS eras,
                                L in {32,48,64}: passes 1-2 copied exactly
                                (caps unchanged), passes 3-4 at near-zero
                                init; per-layer radius x2, 2x parameters
    Comparisons at matched extra optimization: (sh4 - ext2x) and
    (pass4 - ext2x) isolate the receptive field; (ext2x - base) isolates
    optimization.  SHELLS in snf_xy/smearing_o2.py supports only NN1/NN4/
    NN5/NN6 (dr+dc odd, required for checkerboard invertibility); sh4 uses
    all four = the largest supported receptive field.
    WHAT WAS CUT vs the full design, and why: L=96 is measured for base but
    NOT trained (one variant training there costs 6-9 h wall today); fresh
    25-era trainings replaced by warm starts + EXT_ERAS(=6) eras (production
    histories show var(W) plateaus by era ~7-10, and any undertraining biases
    AGAINST the variants, i.e. against the hypothesis -- stated in the
    report); ext2x runs at {48,64} only (48/64 bracket the July-protocol
    volumes; its L=32 cell was the least informative).  Statistics were NOT
    cut: every cell gets the same 30720-sample measurement.

INVERTIBILITY (verified numerically before any training; results in JSON)
    rho_k = rho_max_total/(n_sh*|N_k|) * tanh(raw_k) per shell, so the
    worst-case |Z_x| = sum_k rho_k_max*|N_k| = rho_max_total = 0.24 < 1 for
    ANY shell set -- adding shells shrinks per-shell caps but preserves the
    bound (trained |rho| sit at ~1% of cap, so the halved caps are
    non-binding; verified again per cell via rho_summary).  Checks:
    (a) saturated-parameter worst-case max|Z| == 0.24 on aligned configs;
    (b) float64 forward->inverse round-trip and logJ_f+logJ_i residuals at
    trained-scale AND saturated parameters; (c) autograd log|det J| vs
    analytic dlogJ on L=6 (full composed module); (d) warm-start rho
    equality between production and continued flows (per cell, in JSON).

MEASUREMENT (common to every cell, incl. the reused baselines)
    Fresh production-thermalized prior pool (384 chains, n_therm=max(800,30L)),
    then n_meas=120 batches x meas_batch=256 = 30720 samples with the
    production refresh cadence (1 local sweep per 4 batches).  Per cell:
    var(W) with (a) moving-block bootstrap se over measurement batches
    (block=8 batches = 2 refresh cycles; honest under pool correlation) and
    (b) naive iid delta-method se for contrast; ESS_frac (ess_from_W) with
    block se; PSIS Pareto k-hat of the exp(-W) tail (copied verbatim from
    eta_channels.psis_khat, the G4 audit convention); vortex density of the
    output configs (competing explanation (iii)); peak VRAM
    (torch.cuda.max_memory_allocated) and host RSS; W arrays dumped to npz.

TRAINING (continuation loop = matrix_o2.train_eval loop, wrapped, unchanged
    semantics: Adam base_lr=3e-3, cosine to 5% over EXT_ERAS*6 steps, batch
    96, pool 384, refresh every 4 steps, clip 5.0, loss=<W>).  Gradient
    accumulation (identical expected gradient) keeps the training peak under
    the 3 GB cap; chunk counts are pre-sized from the probe and recorded.

FITS
    Per arm: OLS of ln var(W) on ln V over that arm's volumes; base also
    restricted to {32,48,64} for like-for-like slopes.  Errors: (a)
    residual-based se (dof=n-2, audit convention), (b) parametric bootstrap
    propagating per-cell block se, (c) all pairwise two-point slopes.
    2-point arms (ext2x) get the pairwise slope and per-L deltas.

OUTPUTS
    receptive_field_scaling.json           (incremental, resumable)
    wdump_rf_scaling\W_{arch}_L{L}.npz     (per-cell W (n_meas,batch) + vortex)
    ckpts_rf_scaling\snf_O2_{arch}_local_L{L}_bt1.120_g0.100.pt
    figures_prd\fig_rf_scaling.(pdf|png)   (--analyze_only or end of run)
    reports\receptive_field_scaling_20260813.md  (written by the agent)

RESUMABILITY
    Cell present in JSON -> skipped.  Else npz present -> stats recomputed
    without GPU.  Else own ckpt present -> measure-only.  Else train+measure.
    JSON rewritten after every cell.  --max_hours (default 15) stops
    LAUNCHING new cells past budget; finished cells are kept.

EXPECTED RUNTIME (contended rates measured 2026-08-13 ~09:00; printed per
    cell at startup): full 13-cell plan ~15 h wall at the probe's 4x-July
    contention, less if the five reference jobs finish.  Worst-case budget
    stop drops pass4_L64 first (order puts it last).

GPU-or-CPU: GPU (VRAM-gated >=6000 MiB free before every cell; peak
    allocation cap 3 GB enforced by pre-sized gradient-accumulation chunks).

LAUNCH (from anywhere; the script chdirs to the repo root):
    C:\Users\mxq\miniconda3\envs\torch_env\python.exe ^
        staging_next_experiments\receptive_field_scaling.py
    Options: --archs sh4,pass4 --Ls 32,48; --ext_eras 6; --analyze_only;
    --verify_only; --force.
"""
import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import psutil
import torch

from snf_xy.physics import XYAction, wrap_angle
from snf_xy.mc_local import local_thermalize, local_sweep, init_update_local
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.smearing_o2 import XYStoutSmearingO2, SHELLS
from snf_xy.loading import find_checkpoint, build_flow_from_state
from snf_xy.vram_gate import wait_for_vram, query_free_vram_mib
from snf_xy import flow as fw
from matrix_o2 import ess_from_W, smearing_weight_summary

dtype = torch.float32

BT, GAP = 1.12, 0.10
B0 = BT - GAP
N_STEP = 64
CELL_KEY = f'bt{BT:.3f}_g{GAP:.3f}'
OUT_JSON = 'receptive_field_scaling.json'
WDUMP_DIR = 'wdump_rf_scaling'
CKPT_DIR = 'ckpts_rf_scaling'
PROBE_JSON = os.path.join('staging_next_experiments', '_probe_cost_tmp.json')
VRAM_CAP_MIB = 3072.0
VRAM_SOFT_MIB = 2600.0     # chunk sizing target, leaves headroom below the cap
SEED0 = 20260813

ARCHS = {
    'base':  dict(shells=('NN1', 'NN4'), smearing_steps=2, mode='reuse'),
    'ext2x': dict(shells=('NN1', 'NN4'), smearing_steps=2, mode='extend'),
    'sh4':   dict(shells=('NN1', 'NN4', 'NN5', 'NN6'), smearing_steps=2,
                  mode='warm_shell'),
    'pass4': dict(shells=('NN1', 'NN4'), smearing_steps=4, mode='warm_pass'),
}
DEFAULT_LS = {'base': (32, 48, 64, 96), 'ext2x': (48, 64),
              'sh4': (32, 48, 64), 'pass4': (32, 48, 64)}
# cheapest-first; the pure-optimization control precedes each variant pair at
# the same L; pass4_L64 (most expensive) last so a budget stop hits it first
CELL_ORDER = [('base', 32), ('base', 48), ('base', 64),
              ('sh4', 32), ('pass4', 32), ('base', 96),
              ('ext2x', 48), ('sh4', 48), ('pass4', 48),
              ('ext2x', 64), ('sh4', 64), ('pass4', 64)]
ARCH_IDX = {'base': 0, 'ext2x': 1, 'sh4': 2, 'pass4': 3}
L_IDX = {32: 0, 48: 1, 64: 2, 96: 3}

# NE-MCMC reference cells (audit values, read at analyze time for the figure)
NE_SOURCES = {32: 'matrix_o2_L32.json', 48: 'fill_L48_eta.json',
              64: 'matrix_o2_L64.json', 96: 'fill_L96_eta.json'}

# contended fallback rates measured 2026-08-13 (probe, L=48 row):
# training s per (sample*site) incl. backward; meas fwd s per site at batch 256
TRAIN_RATE_S = {'base': 2.64e-4, 'ext2x': 2.64e-4, 'sh4': 4.17e-4,
                'pass4': 6.20e-4}
MEAS_S_PER_SITE = 7.44 / 2304
MEAS_ARCH_FACTOR = {'base': 1.0, 'ext2x': 1.0, 'sh4': 1.35, 'pass4': 1.75}
THERM_S_PER_SWEEP_PER_SITE = 4.38 / 60 / 2304


# --------------------------------------------------------------------------- #
# PSIS k-hat -- copied VERBATIM from eta_channels.py (psis_khat), so the
# diagnostic convention matches the G4 audit (Vehtari et al.; Zhang &
# Stephens 2009 posterior-mean fit, arviz-style; khat of the exp(-W) tail).
# --------------------------------------------------------------------------- #
def psis_khat(logw, tail_frac=0.2):
    """Pareto k-hat of the importance-ratio tail.
    khat < 0.5: safe; 0.5-0.7: usable; > 0.7: unreliable tail."""
    x = np.sort(np.exp(logw - logw.max()))
    n_tail = max(int(len(x) * tail_frac), 25)
    y = x[-n_tail:] - x[-n_tail - 1]
    y = np.sort(y[y > 0])
    n = len(y)
    m = 30 + int(math.sqrt(n))
    b = 1 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))
    b /= 3.0 * y[int(n / 4 + 0.5) - 1]
    b += 1.0 / y[-1]
    k = np.log1p(-b[:, None] * y).mean(axis=1)   # xi_hat(b)
    ll = n * (np.log(-(b / k)) - k - 1)          # profile log-likelihood
    w = np.exp(ll - ll.max())
    w /= w.sum()
    b_post = float(np.sum(b * w))
    k_post = float(np.log1p(-b_post * y).mean())
    return (n * k_post + 0.5 * 10) / (n + 10)   # weak prior toward 0.5


# --------------------------------------------------------------------------- #
# observables and errors
# --------------------------------------------------------------------------- #
@torch.no_grad()
def vortex_density(theta):
    """Per-config density of non-zero plaquette windings (ref_chain_aware
    convention)."""
    wdx = wrap_angle(torch.roll(theta, -1, dims=2) - theta)
    wdy = wrap_angle(torch.roll(theta, -1, dims=1) - theta)
    wdx_y = wrap_angle(torch.roll(theta, (-1, -1), dims=(1, 2))
                       - torch.roll(theta, -1, dims=1))
    wdy_x = wrap_angle(torch.roll(theta, (-1, -1), dims=(1, 2))
                       - torch.roll(theta, -1, dims=2))
    winding = torch.round((wdx + wdy_x - wdx_y - wdy) / (2 * math.pi))
    return (winding != 0).to(theta.dtype).mean(dim=(1, 2))


@torch.no_grad()
def collect_W_blocks(flow, pool, action, b0, refresh, n_meas, batch,
                     refresh_every=4):
    """matrix_o2.collect_W with the block structure kept: returns W as
    (n_meas, batch) plus the per-batch mean vortex density of the output."""
    Ws, vorts = [], []
    for i in range(n_meas):
        if i % refresh_every == 0:
            pool = refresh(pool, b0)
        idx = torch.randint(0, pool.shape[0], (batch,), device=pool.device)
        x = pool[idx]
        s0 = action(x, b0)
        xo, w, *_ = flow(x, s0)
        Ws.append(w.detach().cpu().numpy())
        vorts.append(float(vortex_density(xo).mean().cpu()))
    return np.stack(Ws), np.asarray(vorts), pool


def block_bootstrap(W2d, n_boot=400, blk=8, seed=0):
    """Moving-block bootstrap over the measurement-batch axis (rows).  Blocks
    of `blk` consecutive batches (= 2 pool-refresh cycles) respect the
    correlation induced by drawing from a slowly-refreshed pool."""
    rng = np.random.default_rng(seed)
    n = W2d.shape[0]
    nblk = int(math.ceil(n / blk))
    var_r, lnv_r, ess_r, mean_r = (np.empty(n_boot) for _ in range(4))
    for r in range(n_boot):
        starts = rng.integers(0, n - blk + 1, nblk)
        rows = np.concatenate([np.arange(s, s + blk) for s in starts])[:n]
        Wb = W2d[rows].ravel()
        v = Wb.var()
        var_r[r], lnv_r[r] = v, np.log(v)
        ess_r[r], mean_r[r] = ess_from_W(Wb), Wb.mean()
    return {'W_var_se': float(var_r.std(ddof=1)),
            'ln_W_var_se': float(lnv_r.std(ddof=1)),
            'ESS_se': float(ess_r.std(ddof=1)),
            'W_mean_se': float(mean_r.std(ddof=1)),
            'n_boot': n_boot, 'block': blk}


def naive_var_se(W):
    """iid delta-method se of var(W): se^2 = (m4 - m2^2)/n."""
    x = W - W.mean()
    n = len(x)
    m2 = float((x ** 2).mean())
    m4 = float((x ** 4).mean())
    return math.sqrt(max(m4 - m2 * m2, 0.0) / n)


def cell_stats(W2d, vorts, seed):
    W = W2d.ravel()
    var = float(W.var())
    bb = block_bootstrap(W2d, seed=seed)
    return {
        'W_var': var, 'W_mean': float(W.mean()),
        'W_var_se_block': bb['W_var_se'], 'W_var_se_naive': naive_var_se(W),
        'ln_W_var_se_block': bb['ln_W_var_se'], 'W_mean_se_block': bb['W_mean_se'],
        'ESS_frac': ess_from_W(W), 'ESS_se_block': bb['ESS_se'],
        'psis_khat': float(psis_khat(-W)),
        'n_samples': int(W.size), 'n_meas': int(W2d.shape[0]),
        'meas_batch': int(W2d.shape[1]),
        'vort_out_mean': float(vorts.mean()), 'vort_out_se': float(
            vorts.std(ddof=1) / math.sqrt(len(vorts))),
        'block_boot': {'n_boot': bb['n_boot'], 'block': bb['block']},
    }


# --------------------------------------------------------------------------- #
# invertibility verification (before any training)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _roundtrip(sm, x):
    xf, _, ljf = sm(x.clone())
    xr, _, lji = sm.inverse(xf.clone())
    derr = float(wrap_angle(xr - x).abs().max())
    jres = float((ljf + lji).abs().max())
    return derr, jres


def verify_arch(name, shells, ss, L=16, seed=1):
    """Numerical invertibility audit of one architecture (float64, CPU)."""
    g = torch.Generator().manual_seed(seed)
    sm = XYStoutSmearingO2(L, L, 2, 'cpu', torch.float64,
                           smearing_steps=ss, shells=shells,
                           rho_max_total=0.24)
    sizes = [len(SHELLS[s]) for s in shells]
    bound = float(sum(c * s for c, s in zip(sm.rho_k_max, sizes)))
    out = {'shells': ','.join(shells), 'smearing_steps': ss,
           'rho_k_max': [float(c) for c in sm.rho_k_max],
           'shell_sizes': sizes, 'worst_case_absZ_bound': bound}

    # (a) saturated params: tanh(60)=1 exactly in float64; aligned config
    # maximises every |z_k| = |N_k| simultaneously
    with torch.no_grad():
        sm.raw.fill_(60.0)
    xa = torch.full((2, L, L), 0.3, dtype=torch.float64)
    xr = torch.rand(4, L, L, generator=g, dtype=torch.float64) * 2 * math.pi
    mz = 0.0
    with torch.no_grad():
        for x in (xa, xr):
            for smi in range(ss):
                for eo in range(2):
                    Zr, Zi = sm._accumulate_Z(x, smi, eo)
                    mz = max(mz, float(torch.sqrt(Zr ** 2 + Zi ** 2).max()))
    out['max_absZ_saturated'] = mz
    derr_s, jres_s = _roundtrip(sm, torch.cat([xa, xr]))
    out['roundtrip_saturated'] = {'max_dtheta': derr_s, 'max_logJ_resid': jres_s}

    # (b) trained-scale params
    with torch.no_grad():
        sm.raw.normal_(0.0, 0.01, generator=g)
    xr2 = torch.rand(16, L, L, generator=g, dtype=torch.float64) * 2 * math.pi
    derr_t, jres_t = _roundtrip(sm, xr2)
    out['roundtrip_trained_scale'] = {'max_dtheta': derr_t,
                                      'max_logJ_resid': jres_t}

    # (c) autograd log|det J| vs analytic dlogJ, L=6, moderate params
    L6 = 6
    sm6 = XYStoutSmearingO2(L6, L6, 2, 'cpu', torch.float64,
                            smearing_steps=ss, shells=shells,
                            rho_max_total=0.24)
    with torch.no_grad():
        sm6.raw.uniform_(-0.5, 0.5, generator=g)
    x0 = (torch.rand(1, L6, L6, generator=g, dtype=torch.float64)
          * 2 * math.pi).ravel()

    def f(v):
        y, _, _ = sm6(v.view(1, L6, L6))
        return y.ravel()

    J = torch.autograd.functional.jacobian(f, x0)
    sign, logdet = torch.linalg.slogdet(J)
    with torch.no_grad():
        _, _, dlj = sm6(x0.view(1, L6, L6))
    out['autograd_check'] = {'sign': float(sign),
                             'logdet_autograd': float(logdet),
                             'dlogJ_analytic': float(dlj[0]),
                             'abs_diff': float(abs(logdet - dlj[0]))}

    ok = (abs(mz - bound) < 1e-9 and bound < 1.0
          and derr_s < 1e-8 and jres_s < 1e-8
          and derr_t < 1e-10 and jres_t < 1e-10
          and float(sign) == 1.0
          and out['autograd_check']['abs_diff'] < 1e-9)
    out['passed'] = bool(ok)
    return out


def verify_all():
    res = {}
    for name, shells, ss in (('base_sm2', ('NN1', 'NN4'), 2),
                             ('sh4_sm2', ('NN1', 'NN4', 'NN5', 'NN6'), 2),
                             ('pass4_sm4', ('NN1', 'NN4'), 4)):
        res[name] = verify_arch(name, shells, ss)
        r = res[name]
        print(f"[verify] {name}: bound={r['worst_case_absZ_bound']:.6f} "
              f"max|Z|sat={r['max_absZ_saturated']:.6f} "
              f"rt_sat={r['roundtrip_saturated']['max_dtheta']:.2e} "
              f"rt_trained={r['roundtrip_trained_scale']['max_dtheta']:.2e} "
              f"jac_diff={r['autograd_check']['abs_diff']:.2e} "
              f"passed={r['passed']}", flush=True)
    if not all(r['passed'] for r in res.values()):
        raise SystemExit('invertibility verification FAILED -- not training')
    return res


# --------------------------------------------------------------------------- #
# warm starts from the production checkpoint
# --------------------------------------------------------------------------- #
def build_fresh_flow(L, shells, ss, device):
    action = XYAction(2)
    betas = torch.linspace(B0 + GAP / N_STEP, BT, N_STEP,
                           device=device, dtype=dtype)
    update = init_update_local(L, L, device, dtype, n_or=2)

    def sf():
        return XYStoutSmearingO2(L, L, 2, device, dtype, smearing_steps=ss,
                                 shells=shells, rho_max_total=0.24)

    return fw.make_SNF(betas, action, update, sf, device), action, betas


def warm_start_from_production(arch, L, device):
    """Build the enlarged flow and copy the production solution into it.

    sh4: caps rho_k_max halve (n_sh 2->4), so raw is rescaled via
         tanh(raw_new) = 2*tanh(raw_old) to keep the PHYSICAL rho of NN1/NN4
         identical; NN5/NN6 are initialised at |rho| = 1e-4, the TRAINED
         production scale (the class's fresh init of 1e-3 would inject a
         perturbation ~10x larger than the trained couplings and bias the
         warm start), with tanh far from saturation so gradients are alive.
    pass4: n_sh unchanged -> caps unchanged; passes 1-2 copied verbatim,
         passes 3-4 initialised at |rho| = 1e-4 (near-identity maps at the
         trained scale).
    Returns (flow, action, check_dict)."""
    src = find_checkpoint(L, BT, GAP, method='O2')
    if src is None:
        raise SystemExit(f'no production ckpt for L={L}')
    sd = torch.load(src, map_location=device, weights_only=False)
    a = ARCHS[arch]
    flow, action, _ = build_fresh_flow(L, a['shells'], a['smearing_steps'],
                                       device)
    new_sd = flow.state_dict()
    old_sd = sd['flow_state']
    RHO_NEW_INIT = 1e-4          # trained production scale (mean |rho|)
    max_dev = 0.0
    max_new = 0.0
    n_copied = 0
    for k, v_old in old_sd.items():
        if not k.endswith('.raw'):
            continue
        v_new = new_sd[k]
        # all bookkeeping on CPU float64; results copied into the (possibly
        # CUDA) state tensor at the end via cross-device slice assignment
        t_old = torch.tanh(v_old.detach().to('cpu', torch.float64))
        if arch == 'sh4':
            caps_all = torch.tensor(
                [0.24 / (4 * len(SHELLS[s])) for s in a['shells']],
                dtype=torch.float64)
            raw01 = torch.atanh((2.0 * t_old).clamp(-0.999999, 0.999999))
            v_new[:, :, :2] = raw01.to(v_new.dtype).to(v_new.device)
            for j in (2, 3):
                v_new[:, :, j] = math.atanh(RHO_NEW_INIT / float(caps_all[j]))
            # physical rho check: cap_new * tanh(raw_new) == cap_old * tanh(raw_old)
            cap_old = torch.tensor([0.24 / (2 * 4), 0.24 / (2 * 8)],
                                   dtype=torch.float64)
            w64 = v_new.detach().to('cpu', torch.float64)
            rho_old = cap_old * t_old
            rho_new = caps_all[:2] * torch.tanh(w64[:, :, :2])
            max_dev = max(max_dev, float((rho_new - rho_old).abs().max()))
            rho_added = caps_all[2:] * torch.tanh(w64[:, :, 2:])
            max_new = max(max_new, float(rho_added.abs().max()))
        else:  # pass4
            caps = torch.tensor([0.24 / (2 * 4), 0.24 / (2 * 8)],
                                dtype=torch.float64)
            v_new[:v_old.shape[0]] = v_old.to(v_new.dtype).to(v_new.device)
            for j in (0, 1):
                v_new[v_old.shape[0]:, :, j] = math.atanh(
                    RHO_NEW_INIT / float(caps[j]))
            w64 = v_new.detach().to('cpu', torch.float64)
            rho_old = caps * t_old
            rho_new = caps * torch.tanh(w64[:v_old.shape[0]])
            max_dev = max(max_dev, float((rho_new - rho_old).abs().max()))
            rho_added = caps * torch.tanh(w64[v_old.shape[0]:])
            max_new = max(max_new, float(rho_added.abs().max()))
        new_sd[k] = v_new
        n_copied += 1
    flow.load_state_dict(new_sd)
    check = {'source_ckpt': src, 'n_layers_copied': n_copied,
             'max_abs_rho_deviation': max_dev,
             'max_abs_rho_new_terms': max_new,
             'rho_new_init': RHO_NEW_INIT,
             'passed': bool(max_dev < 1e-7 and max_new < 5e-4)}
    if not check['passed']:
        raise SystemExit(f'warm start check failed: {check}')
    return flow, action, check


# --------------------------------------------------------------------------- #
# training (production-parity wrapper around the matrix_o2.train_eval loop)
# --------------------------------------------------------------------------- #
def train_flow(flow, pool, action, b0, refresh, device, n_era=6, n_epoch=6,
               batch=96, base_lr=3e-3, n_chunks=1, seed=0):
    """The exact matrix_o2.train_eval optimizer loop (Adam, cosine to 5%,
    refresh every 4 steps, clip 5.0, loss=<W>), on an EXISTING flow, with
    optional gradient accumulation over `n_chunks` (identical expected
    gradient: sum of chunk-sum losses / batch)."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(flow.parameters(), lr=base_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=n_era * n_epoch, eta_min=base_lr * 0.05)
    t0 = time.time()
    step = 0
    train_history = []
    for era in range(n_era):
        last_loss = float('nan')
        last_var = float('nan')
        for _ in range(n_epoch):
            if step % 4 == 0:
                pool = refresh(pool, b0)
            idx = torch.randint(0, pool.shape[0], (batch,), device=device)
            opt.zero_grad()
            skip = False
            loss_acc = 0.0
            w_all = []
            for ch in torch.chunk(idx, n_chunks):
                x = pool[ch]
                s0 = action(x, b0).detach()
                xo, w, *_ = flow(x, s0)
                loss_c = w.sum() / batch
                if not torch.isfinite(loss_c):
                    skip = True
                    break
                loss_c.backward()
                loss_acc += float(loss_c.detach().cpu())
                w_all.append(w.detach())
            if skip:
                opt.zero_grad()
                sched.step()
                step += 1
                continue
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            last_loss = loss_acc
            last_var = float(torch.cat(w_all).var().cpu())
        train_history.append({'era': era, 'loss': last_loss, 'W_var': last_var,
                              'lr': float(opt.param_groups[0]['lr']),
                              'weights': smearing_weight_summary(flow)})
    return train_history, time.time() - t0, pool


def my_ckpt_path(arch, L):
    return os.path.join(CKPT_DIR,
                        f'snf_O2_{arch}_local_L{L}_{CELL_KEY}.pt')


def save_ckpt(flow, arch, L, hist, seed, continued_from=None, ext_eras=None):
    os.makedirs(CKPT_DIR, exist_ok=True)
    a = ARCHS[arch]
    torch.save({'flow_state': flow.state_dict(), 'method': 'O2',
                'kernel': 'local', 'L': L, 'beta0': B0, 'beta_tar': BT,
                'n_step': N_STEP, 'smearing_steps': a['smearing_steps'],
                'shells': ','.join(a['shells']), 'rho_max': 0.24,
                'train_history': hist, 'arch': arch, 'seed': seed,
                'continued_from': continued_from, 'ext_eras': ext_eras},
               my_ckpt_path(arch, L))


# --------------------------------------------------------------------------- #
# cost model (probe-based with measured contended fallbacks) -- printed first
# --------------------------------------------------------------------------- #
def load_probe():
    if os.path.exists(PROBE_JSON):
        with open(PROBE_JSON, encoding='utf-8') as f:
            return json.load(f)
    return None


def expected_cell_cost(probe, arch, L, n_meas, meas_batch, ext_eras):
    """(therm_s, train_s, meas_s) estimates for one cell."""
    key = {'base': 'base', 'ext2x': 'base', 'sh4': 'sh4',
           'pass4': 'pass4'}[arch]
    V = L * L
    p = (probe or {}).get(str(L), {})
    n_steps = 0 if arch == 'base' else ext_eras * 6
    if key in p:
        step96 = p[key]['step_s'] * 96.0 / p[key]['train_bs']
    else:
        step96 = TRAIN_RATE_S[arch] * 96 * V
    train_s = n_steps * step96
    fwd = p.get('meas256', {}).get('fwd_s', MEAS_S_PER_SITE * V)
    meas_s = (n_meas * fwd * (meas_batch / 256.0)
              * MEAS_ARCH_FACTOR[arch])
    therm60 = p.get('therm60_s', THERM_S_PER_SWEEP_PER_SITE * 60 * V)
    therm_s = therm60 / 60.0 * max(800, 30 * L)
    return therm_s, train_s, meas_s


def train_chunks_needed(probe, arch, L):
    """Smallest chunk count keeping projected training peak < VRAM_SOFT_MIB.
    Activation memory is linear in (chunk samples)*V; anchored on probe rows."""
    key = {'base': 'base', 'ext2x': 'base', 'sh4': 'sh4',
           'pass4': 'pass4'}[arch]
    fixed = 120.0
    act96 = None
    p = probe or {}
    if str(L) in p and key in p[str(L)]:
        st = p[str(L)][key]
        act96 = (st['peak_mib'] - fixed) * (96.0 / st['train_bs'])
    else:
        for Lp in (64, 48, 32):
            if str(Lp) in p and key in p[str(Lp)]:
                st = p[str(Lp)][key]
                act96 = ((st['peak_mib'] - fixed) * (96.0 / st['train_bs'])
                         * (L * L) / (Lp * Lp))
                break
    if act96 is None:
        # measured activation densities (KiB per sample-site), 2026-08-13
        dens = {'base': 25.0, 'sh4': 37.0, 'pass4': 53.5}[key]
        act96 = dens * 96 * L * L / 1024.0
    for c in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
        if fixed + act96 / c < VRAM_SOFT_MIB:
            return c, fixed + act96
    return 48, fixed + act96


# --------------------------------------------------------------------------- #
# one cell
# --------------------------------------------------------------------------- #
def run_cell(arch, L, args, probe, results):
    key = f'{arch}_L{L}'
    seed = SEED0 + 100 * ARCH_IDX[arch] + L_IDX[L]
    a = ARCHS[arch]
    device = args.device
    os.makedirs(WDUMP_DIR, exist_ok=True)
    npz_path = os.path.join(WDUMP_DIR, f'W_{arch}_L{L}.npz')
    cell = {'arch': arch, 'L': L, 'V': L * L, 'shells': ','.join(a['shells']),
            'smearing_steps': a['smearing_steps'], 'seed': seed,
            'beta_tar': BT, 'gap': GAP, 'n_step': N_STEP,
            'ext_eras': (None if arch == 'base' else args.ext_eras)}
    t_wall = time.time()

    # ---- path 1: recompute from an existing W dump (no GPU) ----
    if os.path.exists(npz_path) and not args.force:
        d = np.load(npz_path)
        cell.update(cell_stats(d['W'].astype(np.float64), d['vort'], seed))
        cell.update({'source': 'npz_reanalysis', 'wdump': npz_path,
                     'wall_s': time.time() - t_wall})
        results[key] = cell
        print(f'[{key}] reanalysed from {npz_path}', flush=True)
        return

    # ---- GPU work needed ----
    wait_for_vram(min_free_mib=args.min_free_mib, poll_s=60)
    free0 = query_free_vram_mib()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    np.random.seed(seed)

    action = XYAction(2)
    delta0 = min(math.pi, 2.0 / max(B0, 0.2))
    masks = checkerboard_masks(L, L, device, dtype)

    def refresh(pl, b):
        return local_sweep(pl, b, 1.0, delta0, masks, n_or=1)

    t0 = time.time()
    pool = local_thermalize(384, L, B0, 1.0, device, dtype,
                            n_therm=max(800, 30 * L), n_or=2)
    therm_s = time.time() - t0

    train_s = 0.0
    hist = None
    n_chunks = 1
    ckpt_used = None
    warm_check = None

    if arch == 'base':
        ckpt_used = find_checkpoint(L, BT, GAP, method='O2')
        if ckpt_used is None:
            raise SystemExit(f'no production ckpt for L={L}')
        sd = torch.load(ckpt_used, map_location=device, weights_only=False)
        flow, action, _ = build_flow_from_state(sd, device, dtype, n_or=2)
        source = 'production_ckpt'
    elif os.path.exists(my_ckpt_path(arch, L)) and not args.force:
        ckpt_used = my_ckpt_path(arch, L)
        sd = torch.load(ckpt_used, map_location=device, weights_only=False)
        flow, action, _ = build_flow_from_state(sd, device, dtype, n_or=2)
        source = 'own_ckpt_reused'
    else:
        n_chunks, proj = train_chunks_needed(probe, arch, L)
        print(f'[{key}] continuing training: +{args.ext_eras} eras, '
              f'n_chunks={n_chunks} (projected bs96 peak {proj:.0f} MiB)',
              flush=True)
        if arch == 'ext2x':
            src = find_checkpoint(L, BT, GAP, method='O2')
            if src is None:
                raise SystemExit(f'no production ckpt to extend for L={L}')
            sd = torch.load(src, map_location=device, weights_only=False)
            flow, action, _ = build_flow_from_state(sd, device, dtype, n_or=2)
            warm_check = {'source_ckpt': src}
            source = 'extended_production_ckpt'
        else:
            flow, action, warm_check = warm_start_from_production(arch, L,
                                                                  device)
            source = f'warm_start_{arch}'
        hist, train_s, pool = train_flow(
            flow, pool, action, B0, refresh, device, n_era=args.ext_eras,
            n_chunks=n_chunks, seed=seed)
        save_ckpt(flow, arch, L, hist, seed,
                  continued_from=warm_check.get('source_ckpt'),
                  ext_eras=args.ext_eras)
        ckpt_used = my_ckpt_path(arch, L)
    peak_train = torch.cuda.max_memory_allocated() / 2 ** 20

    # ---- common measurement ----
    flow.eval()
    wait_for_vram(min_free_mib=args.min_free_mib, poll_s=60)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    W2d, vorts, pool = collect_W_blocks(flow, pool, action, B0, refresh,
                                        args.n_meas, args.meas_batch)
    meas_s = time.time() - t0
    peak_meas = torch.cuda.max_memory_allocated() / 2 ** 20

    np.savez_compressed(npz_path, W=W2d.astype(np.float32), vort=vorts,
                        arch=arch, L=L, seed=seed)

    cell.update(cell_stats(W2d.astype(np.float64), vorts, seed))
    cell.update({
        'source': source, 'ckpt': ckpt_used, 'wdump': npz_path,
        'n_chunks_train': n_chunks,
        'warm_start_check': warm_check,
        'rho_summary': smearing_weight_summary(flow),
        'times': {'therm_s': therm_s, 'train_s': train_s, 'meas_s': meas_s},
        'wall_s': time.time() - t_wall,
        'vram': {'free_start_mib': free0,
                 'peak_train_mib': round(peak_train, 1),
                 'peak_meas_mib': round(peak_meas, 1),
                 'cap_mib': VRAM_CAP_MIB,
                 'cap_respected': bool(max(peak_train, peak_meas)
                                       <= VRAM_CAP_MIB)},
        'rss_gb': round(psutil.Process().memory_info().rss / 2 ** 30, 2),
    })
    if hist is not None:
        cell['train_W_var_by_era'] = [h['W_var'] for h in hist]
        cell['train_lr_by_era'] = [h['lr'] for h in hist]
        cell['rho_by_era_absmean'] = [h['weights']['rho_abs_mean']
                                      for h in hist if h['weights']]
    if max(peak_train, peak_meas) > VRAM_CAP_MIB:
        print(f'[{key}] WARNING: peak VRAM '
              f'{max(peak_train, peak_meas):.0f} MiB EXCEEDED the '
              f'{VRAM_CAP_MIB:.0f} MiB cap', flush=True)
    results[key] = cell
    del flow, pool
    torch.cuda.empty_cache()
    print(f"[{key}] varW={cell['W_var']:.4f}(se {cell['W_var_se_block']:.4f}) "
          f"ESS={cell['ESS_frac']:.5f} khat={cell['psis_khat']:.3f} "
          f"vort={cell['vort_out_mean']:.5f} peakMiB="
          f"{max(peak_train, peak_meas):.0f} wall={cell['wall_s']:.0f}s",
          flush=True)


# --------------------------------------------------------------------------- #
# fits + figure
# --------------------------------------------------------------------------- #
def ols_slope(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xm, ym = x.mean(), y.mean()
    sxx = ((x - xm) ** 2).sum()
    slope = ((x - xm) * (y - ym)).sum() / sxx
    inter = ym - slope * xm
    resid = y - (inter + slope * x)
    n = len(x)
    se_res = (math.sqrt((resid ** 2).sum() / (n - 2) / sxx)
              if n > 2 else float('nan'))
    return slope, inter, se_res


def fit_cells(cells, seed=0, n_boot=2000):
    cells = sorted(cells, key=lambda c: c['L'])
    Ls = [c['L'] for c in cells]
    x = np.log([c['L'] ** 2 for c in cells])
    y = np.log([c['W_var'] for c in cells])
    se = np.array([c['ln_W_var_se_block'] for c in cells])
    if len(x) == 2:
        sl = float((y[1] - y[0]) / (x[1] - x[0]))
        sl_se = float(math.sqrt(se[0] ** 2 + se[1] ** 2) / (x[1] - x[0]))
        return {'Ls': Ls, 'n_points': 2, 'exponent': sl,
                'exponent_se_meas_boot': sl_se,
                'exponent_se_residual': float('nan'),
                'intercept': float(y[0] - sl * x[0]),
                'pairwise_slopes': {}, 'lnV': x.tolist(),
                'ln_varW': y.tolist(), 'ln_varW_se': se.tolist()}
    slope, inter, se_res = ols_slope(x, y)
    rng = np.random.default_rng(seed)
    sl_b = np.empty(n_boot)
    for r in range(n_boot):
        sl_b[r] = ols_slope(x, y + rng.normal(0, se))[0]
    pair = {}
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            pair[f'L{Ls[i]}-L{Ls[j]}'] = float((y[j] - y[i]) / (x[j] - x[i]))
    return {'Ls': Ls, 'n_points': len(x), 'exponent': float(slope),
            'exponent_se_residual': float(se_res),
            'exponent_se_meas_boot': float(sl_b.std(ddof=1)),
            'intercept': float(inter), 'pairwise_slopes': pair,
            'lnV': x.tolist(), 'ln_varW': y.tolist(),
            'ln_varW_se': se.tolist()}


def ne_reference():
    """Audited NE-MCMC var(W) at bt=1.12 g=0.10 straight from the production
    JSONs (reference line for the figure; n=2880 each, audit protocol)."""
    out = {}
    for L, f in NE_SOURCES.items():
        try:
            with open(f, encoding='utf-8') as fh:
                d = json.load(fh)
            out[L] = float(d['cells']['bt1.120_g0.100']['NE']['W_var'])
        except Exception:
            pass
    return out


def analyze(results):
    fits = {}
    for arch in ARCHS:
        cells = [c for c in results.values()
                 if c['arch'] == arch and 'W_var' in c]
        if len(cells) >= 2:
            fits[arch] = fit_cells(cells, seed=SEED0 + ARCH_IDX[arch])
    # base restricted to the variant volumes, for like-for-like slopes
    sub = [c for c in results.values()
           if c['arch'] == 'base' and c['L'] in (32, 48, 64)
           and 'W_var' in c]
    if len(sub) >= 2:
        fits['base_L32_64'] = fit_cells(sub, seed=SEED0 + 9)
    ne = ne_reference()
    if len(ne) >= 3:
        Ls = sorted(ne)
        sl, inter, se_res = ols_slope(np.log([L * L for L in Ls]),
                                      np.log([ne[L] for L in Ls]))
        fits['NE_audit_reference'] = {
            'Ls': Ls, 'n_points': len(Ls), 'exponent': float(sl),
            'exponent_se_residual': float(se_res), 'intercept': float(inter),
            'varW': {str(L): ne[L] for L in Ls},
            'note': 'audit production JSONs, n=2880 per cell'}
    # per-L ratios vs base and vs ext2x
    comp = {}
    for arch in ('ext2x', 'sh4', 'pass4'):
        rows = {}
        for L in (32, 48, 64, 96):
            v = results.get(f'{arch}_L{L}')
            if not (v and 'W_var' in v):
                continue
            row = {}
            for refname in ('base', 'ext2x'):
                if refname == arch:
                    continue
                b = results.get(f'{refname}_L{L}')
                if b and 'W_var' in b:
                    r = v['W_var'] / b['W_var']
                    r_se = r * math.sqrt(
                        (v['W_var_se_block'] / v['W_var']) ** 2
                        + (b['W_var_se_block'] / b['W_var']) ** 2)
                    row[f'varW_ratio_to_{refname}'] = r
                    row[f'varW_ratio_to_{refname}_se'] = r_se
            if row:
                rows[str(L)] = row
        comp[arch] = rows
    # exponent differences (meas-boot errors only; model scatter noted)
    diffs = {}
    for a1, a2 in (('sh4', 'ext2x'), ('pass4', 'ext2x'), ('sh4', 'base_L32_64'),
                   ('pass4', 'base_L32_64'), ('ext2x', 'base_L32_64')):
        if a1 in fits and a2 in fits:
            d = fits[a1]['exponent'] - fits[a2]['exponent']
            se = math.sqrt(fits[a1]['exponent_se_meas_boot'] ** 2
                           + fits[a2]['exponent_se_meas_boot'] ** 2)
            diffs[f'{a1}_minus_{a2}'] = {'d_exponent': d, 'se_meas': se}
    return fits, comp, diffs


def make_figure(results, fits):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from prd_style import apply, ONE_COL_SQUARE, COLORS, remove_title
    apply()
    style = {'base':  (COLORS['blue'], 'o', 'NN1,NN4 sm2 (prod.)'),
             'ext2x': (COLORS['sky'], 's', '+6 eras (control)'),
             'sh4':   (COLORS['red'], 'D', '+NN5,NN6 (+6 eras)'),
             'pass4': (COLORS['green'], '^', 'sm 2$\\to$4 (+6 eras)')}
    fig, ax = plt.subplots(figsize=ONE_COL_SQUARE)
    for arch, (col, mk, lbl) in style.items():
        cells = sorted((c for c in results.values()
                        if c['arch'] == arch and 'W_var' in c),
                       key=lambda c: c['L'])
        if not cells:
            continue
        V = np.array([c['V'] for c in cells], float)
        v = np.array([c['W_var'] for c in cells])
        e = np.array([c['W_var_se_block'] for c in cells])
        f = fits.get(arch)
        if f and f['n_points'] >= 3:
            lbl = lbl + fr" $\alpha={f['exponent']:.2f}"\
                        fr"({max(1, round(f['exponent_se_residual'] * 100)):.0f})$"
            Vf = np.geomspace(V.min() * 0.85, V.max() * 1.18, 40)
            ax.plot(Vf, np.exp(f['intercept']) * Vf ** f['exponent'], '-',
                    color=col, lw=0.8, alpha=0.85)
        elif f and f['n_points'] == 2:
            lbl = lbl + fr" $\alpha={f['exponent']:.2f}$ (2 pts)"
            Vf = np.geomspace(V.min() * 0.85, V.max() * 1.18, 40)
            ax.plot(Vf, np.exp(f['intercept']) * Vf ** f['exponent'], ':',
                    color=col, lw=0.7, alpha=0.8)
        ax.errorbar(V, v, yerr=e, fmt=mk, color=col, ms=3.2, mfc='white',
                    mew=0.7, capsize=1.8, lw=0.7, ls='none', label=lbl)
    f = fits.get('NE_audit_reference')
    if f:
        V = np.array([L * L for L in f['Ls']], float)
        v = np.array([f['varW'][str(L)] for L in f['Ls']])
        Vf = np.geomspace(V.min() * 0.85, V.max() * 1.18, 40)
        ax.plot(Vf, np.exp(f['intercept']) * Vf ** f['exponent'], '--',
                color=COLORS['gray'], lw=0.7, alpha=0.9)
        ax.plot(V, v, marker='v', color=COLORS['gray'], ms=2.8, ls='none',
                mfc='none', mew=0.6,
                label=fr"NE-MCMC audit $\alpha={f['exponent']:.2f}$")
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$V = L^2$')
    ax.set_ylabel(r'$\mathrm{var}(W)$')
    ax.text(0.04, 0.97, '(a)', transform=ax.transAxes, va='top', fontsize=7)
    ax.legend(loc='lower right', fontsize=5.4)
    remove_title(ax)
    fig.tight_layout()
    os.makedirs('figures_prd', exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join('figures_prd', f'fig_rf_scaling.{ext}'),
                    dpi=300)
    plt.close(fig)
    print('saved -> figures_prd/fig_rf_scaling.(pdf|png)', flush=True)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def save_json(payload):
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archs', type=str, default='base,ext2x,sh4,pass4')
    ap.add_argument('--Ls', type=str, default='',
                    help='override volumes for ALL selected archs, e.g. 32,48')
    ap.add_argument('--ext_eras', type=int, default=6,
                    help='continuation eras for ext2x/sh4/pass4 (6 epochs each)')
    ap.add_argument('--n_meas', type=int, default=120)
    ap.add_argument('--meas_batch', type=int, default=256)
    ap.add_argument('--min_free_mib', type=int, default=6000)
    ap.add_argument('--max_hours', type=float, default=15.0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--analyze_only', action='store_true')
    ap.add_argument('--verify_only', action='store_true')
    args = ap.parse_args()

    payload = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, encoding='utf-8') as f:
            payload = json.load(f)
    results = payload.get('cells', {})
    meta = payload.get('meta', {})

    if args.verify_only:
        payload['invertibility'] = verify_all()
        payload.setdefault('meta', meta)
        payload['cells'] = results
        save_json(payload)
        return

    if args.analyze_only:
        fits, comp, diffs = analyze(results)
        payload['fits'] = fits
        payload['comparisons'] = comp
        payload['exponent_differences'] = diffs
        save_json(payload)
        make_figure(results, fits)
        print(json.dumps({k: {'exponent': v.get('exponent'),
                              'se_res': v.get('exponent_se_residual'),
                              'se_meas': v.get('exponent_se_meas_boot'),
                              'n': v.get('n_points')}
                          for k, v in fits.items()}, indent=1))
        return

    device = args.device if torch.cuda.is_available() else 'cpu'
    args.device = device
    probe = load_probe()

    sel_archs = args.archs.split(',')
    ls_override = ([int(x) for x in args.Ls.split(',')] if args.Ls else None)
    plan = [(a, L) for (a, L) in CELL_ORDER
            if a in sel_archs
            and L in (ls_override or DEFAULT_LS[a])]

    # ---- expected costs, printed up front ----
    print(f'\n=== receptive-field scaling @ bt={BT}, gap={GAP}, '
          f'n_step={N_STEP} | {len(plan)} cells | +{args.ext_eras} eras | '
          f'measurement {args.n_meas}x{args.meas_batch} ===', flush=True)
    print(f'{"cell":>12s} {"therm":>7s} {"train":>8s} {"meas":>7s} '
          f'{"cum_h":>6s}')
    cum = 0.0
    for a, L in plan:
        th, tr, me = expected_cell_cost(probe, a, L, args.n_meas,
                                        args.meas_batch, args.ext_eras)
        done = f'{a}_L{L}' in results and not args.force
        if not done:
            cum += th + tr + me
        print(f'{a + "_L" + str(L):>12s} {th:>6.0f}s {tr:>7.0f}s '
              f'{me:>6.0f}s {cum / 3600:>6.2f}'
              + ('  [done]' if done else ''), flush=True)
    print(f'expected total ~{cum / 3600:.1f} h at the measured contended '
          f'rates (2026-08-13 probe; ~4x July)\n', flush=True)

    if 'invertibility' not in payload:
        payload['invertibility'] = verify_all()

    meta.update({
        'beta_tar': BT, 'gap': GAP, 'beta0': B0, 'n_step': N_STEP,
        'design': 'warm-start continuation from audited production ckpts; '
                  'all trained arms get identical +ext_eras optimization; '
                  'sh4/pass4 vs ext2x isolates the receptive field at '
                  'matched extra optimization',
        'measurement': {'n_meas': args.n_meas, 'meas_batch': args.meas_batch,
                        'refresh_every': 4, 'pool': 384,
                        'n_therm': 'max(800,30L)'},
        'training': {'batch': 96, 'pool': 384, 'ext_eras': args.ext_eras,
                     'N_epoch': 6, 'base_lr': 3e-3, 'rho_max_total': 0.24,
                     'kernel': 'local', 'n_or': 2, 'loss': 'mean W',
                     'clip': 5.0,
                     'note': 'cosine restart over ext_eras*6 steps; '
                             'production loop semantics (matrix_o2.train_eval)'
                             ' with gradient accumulation for the 3 GB cap'},
        'cuts_vs_full_design': [
            'L=96 not trained (6-9 h/cell at measured contention); base '
            'measured at L=96 anyway (4-point baseline fit)',
            'fresh 25-era trainings replaced by warm starts + ext_eras '
            'continuation (production histories plateau by era ~7-10; any '
            'undertraining biases AGAINST the variants)',
            'ext2x control at L in {48,64} only',
            'statistics NOT cut: 30720 samples per cell everywhere'],
        'seed0': SEED0, 'torch': torch.__version__,
        'gpu': (torch.cuda.get_device_name(0) if device.startswith('cuda')
                else None),
        'excluded': 'L=128 (PSIS khat > 0.7 in the audit; estimator '
                    'unconverged)',
    })
    payload['meta'] = meta
    payload['cells'] = results

    t_start = time.time()
    stopped = None
    for a, L in plan:
        key = f'{a}_L{L}'
        if key in results and not args.force:
            print(f'[skip] {key} already in {OUT_JSON}', flush=True)
            continue
        elapsed_h = (time.time() - t_start) / 3600
        if elapsed_h > args.max_hours:
            stopped = (f'budget stop after {elapsed_h:.1f} h: remaining cells '
                       f'not launched (resumable)')
            print(f'[budget] {stopped}', flush=True)
            break
        try:
            run_cell(a, L, args, probe, results)
        except Exception:
            import traceback
            print(f'[{key}] FAILED (cell skipped, resumable):', flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            torch.cuda.empty_cache()
            continue
        payload['cells'] = results
        fits, comp, diffs = analyze(results)
        payload['fits'] = fits
        payload['comparisons'] = comp
        payload['exponent_differences'] = diffs
        payload['budget_stop'] = stopped
        payload['total_wall_h'] = (time.time() - t_start) / 3600
        save_json(payload)

    fits, comp, diffs = analyze(results)
    payload['fits'] = fits
    payload['comparisons'] = comp
    payload['exponent_differences'] = diffs
    payload['budget_stop'] = stopped
    payload['total_wall_h'] = (time.time() - t_start) / 3600
    payload['peak_rss_gb'] = round(
        psutil.Process().memory_info().rss / 2 ** 30, 2)
    save_json(payload)
    make_figure(results, fits)

    print('\n=== exponent summary (ln varW vs ln V) ===')
    for k, v in fits.items():
        print(f"{k:>22s}: alpha={v['exponent']:.3f} "
              f"+- {v.get('exponent_se_residual', float('nan')):.3f} (res) "
              f"+- {v.get('exponent_se_meas_boot', float('nan')):.3f} (meas) "
              f"[{v['n_points']} pts]", flush=True)
    print(f'saved -> {OUT_JSON}')


if __name__ == '__main__':
    main()
