#!/usr/bin/env python3
r"""First end-to-end SNF training for U(1), SU(2) and SU(3) on a matched
anneal protocol, and the first measurement of the work variance per degree of
freedom across the three groups.

Theories (one L x L periodic lattice, one protocol):

  u1   2D XY model          S = -beta sum_{x,mu} cos(th_x - th_{x+mu})     d = 1
  su2  2D SU(2) PCM = O(4)  S = -beta sum_{x,mu} u_x . u_{x+mu}            d = 3
  su3  2D SU(3) PCM         S = -(beta/3) sum_{x,mu} Re Tr(U_x^dag U')     d = 8

d = dim of the group manifold.  Headline observable:

    epsbar^2 = var(W) / (V d),     V = L^2,

for the NE baseline (transport = identity) and for the trained SNF, plus the
ratios epsbar^2(SU(N)) / epsbar^2(U(1)).

Protocol, identical across the three groups:
  * one volume L, one ladder of n_step couplings beta_k = beta0 + k*gap/n_step;
  * per anneal step: one deterministic transport layer (SNF only) followed by
    one stochastic kernel application (1 Metropolis or heat-bath sweep + n_or
    overrelaxation sweeps) -- the layer order of snf_xy/flow.py::make_SNF;
  * kernels: U(1) local Metropolis + OR, SU(2) local Metropolis + OR (not the
    Wolff cluster update: the design point is local kernels inside the path),
    SU(3) Cabibbo-Marinari heat bath + OR;
  * windows chosen so xi_2nd(beta_t)/L ~ 0.2 and xi_2nd grows by ~3 across
    the window;
  * NE baseline = the same path with the transport removed, so NE and SNF are
    matched by construction;
  * identical optimiser, era/epoch budget, learning-rate schedule, batch size,
    training seed and evaluation statistics.

Work convention (snf_xy/flow.py): W = S_t(x_T) - S_0(x_0) - Q - logJ, logJ
with coefficient 1 (intrinsic real coordinates w.r.t. Haar; see the
"Work accounting" paragraph of su3/transport_su3.py).

Exactness checks, run before anything else is trusted:
  * the flow container reproduces snf_xy.flow.Flow bit-for-bit on u1;
  * the fast SU(3) transport reproduces su3/transport_su3.py to ~1e-12, and
    forward/inverse round-trips with cancelling log-Jacobians;
  * the SU(2) transport forward/inverse round-trips;
  * Jarzynski: <exp(-(W - dF))> = 1 with dF from an independent thermodynamic
    integration over the same ladder (dF/dbeta = <S(x, beta=1)>_beta, all
    three actions being linear in beta), composite Simpson, lane jackknife.

Everything is resumable: per-group JSON in sun_demo/out/results_<group>.json
with a stage_status map; completed stages are skipped.  All GPU work is gated
on nvidia-smi free VRAM (snf_xy/vram_gate.py) and capped with
set_per_process_memory_fraction.  No existing file is modified.

Usage:
  python sun_demo/train_sun_demo.py --group u1  --stage all
  python sun_demo/train_sun_demo.py --group su2 --stage all
  python sun_demo/train_sun_demo.py --group su3 --stage all
  python sun_demo/train_sun_demo.py --merge
  python sun_demo/train_sun_demo.py --group su3 --stage selftest
  python sun_demo/train_sun_demo.py --group su3 --bench
"""
import argparse
import json
import math
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT, os.path.join(ROOT, "su2")]

import numpy as np
import torch

OUT_DIR = os.path.join(HERE, "out")
LOG_DIR = os.path.join(OUT_DIR, "logs")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

SEED = 20260813
SEED_TRAIN = 777001          # identical across groups, by design
STAGE_ORDER = ["selftest", "prescan", "ref", "ti", "ne", "train", "snf"]
STAGE_ID = {s: i + 1 for i, s in enumerate(STAGE_ORDER)}
GROUP_ID = {"u1": 1, "su2": 2, "su3": 3}
GROUP_D = {"u1": 1, "su2": 3, "su3": 8}
GROUP_LABEL = {"u1": "U(1)", "su2": "SU(2)", "su3": "SU(3)"}

PROTOCOL = dict(
    L=16, n_step=24, batch=96, n_or=2, refresh_sweeps=4,
    eras=15, epochs=8, lr=3e-3, lr_min_frac=0.05, clip=5.0,
    var_reg=0.0,
    eval_n_meas=48,
    ti_therm=30, ti_meas=120,
    pre_meas=400, pre_gap=2,
    n_boot=600,
    xi_over_L_target=0.20, xi_ratio_target=3.0,
)
# per-group equilibrium settings (B lanes x n_meas measurements, gap sweeps
# between measurements); SU(3) sweeps cost ~10x the U(1) ones
REF_CFG = {
    "u1":  dict(B=128, n_therm=1200, n_meas=1500, gap=2),
    "su2": dict(B=128, n_therm=1200, n_meas=1500, gap=2),
    "su3": dict(B=96,  n_therm=600,  n_meas=800,  gap=2),
}
PRE_THERM = {"u1": 800, "su2": 800, "su3": 400}
PRE_B = {"u1": 96, "su2": 96, "su3": 64}

# Window seeds.  SU(2)/SU(3) start from the stored equilibrium scans
# (see theory/snf_sun_demo_notes.md section 2) and are corrected by one
# measured point at L; U(1) has no stored xi table, so it is bracketed.
WINDOW_SEED = {
    # xi(1.62) = 3.054, xi(1.80) = 4.642  ->  d ln xi / d beta = 2.326
    "su2": dict(bt_seed=1.64, slope=2.326, bt_clamp=0.15, bt_lo=1.40, bt_hi=1.95),
    # xi(4.50) = 3.009, xi(4.80) = 4.420  ->  d ln xi / d beta = 1.282
    "su3": dict(bt_seed=4.55, slope=1.282, bt_clamp=0.30, bt_lo=4.00, bt_hi=5.00),
    # U(1): BKT point beta_c ~ 1.12 is excluded on purpose.  beta_t is capped
    # at 1.02 so the endpoint stays clearly on the disordered side.
    "u1": dict(bt_cands=[0.85, 0.95, 1.02], b0_cands=[0.50, 0.65, 0.78],
               bt_lo=0.60, bt_hi=1.02),
}

SMOKE_PATCH = dict(L=8, n_step=6, batch=16, eras=2, epochs=3, eval_n_meas=6,
                   ti_therm=6, ti_meas=10, pre_meas=40, n_boot=60,
                   refresh_sweeps=2)
SMOKE_REF = dict(B=24, n_therm=120, n_meas=100, gap=1)
SMOKE_PRE_THERM = {"u1": 120, "su2": 120, "su3": 80}
SMOKE_PRE_B = {"u1": 16, "su2": 16, "su3": 16}

_SFX = ""          # "_smoke" in smoke mode, so real results are never touched


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_json(path, payload):
    """UTF-8 write via a temp file, then verify: no null bytes, valid JSON."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, default=float)
    with open(tmp, "rb") as f:
        raw = f.read()
    if b"\x00" in raw:
        raise RuntimeError(f"null byte in {tmp}")
    json.loads(raw.decode("utf-8"))
    os.replace(tmp, path)


def results_path(group):
    return os.path.join(OUT_DIR, f"results_{group}{_SFX}.json")


def load_results(group):
    p = results_path(group)
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"group": group, "d": GROUP_D[group], "stage_status": {},
            "resources": {}}


def mem_snapshot(device):
    rep = {}
    try:
        from su3.util import peak_host_ram_mib
        rep["peak_host_ram_mib"] = round(peak_host_ram_mib(), 1)
    except Exception:
        pass
    if device.startswith("cuda") and torch.cuda.is_available() \
            and torch.cuda.is_initialized():
        rep["peak_vram_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        rep["peak_vram_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    return rep


# ------------------------------------------------------------------------- #
# statistics (conventions of ref_chain_aware.py: lanes = independent chains,
# delete-one-lane jackknife for equilibrium runs, bootstrap over lanes for
# the flow estimators)
# ------------------------------------------------------------------------- #
def ess_from_W(W):
    lw = -np.asarray(W, dtype=np.float64).ravel()
    lw = lw - lw.max()
    wn = np.exp(lw)
    wn /= wn.sum()
    return float((wn.sum() ** 2) / (wn ** 2).sum() / lw.size)


def dF_hat_from_W(W):
    w = np.asarray(W, dtype=np.float64).ravel()
    m = (-w).max()
    return float(-(m + np.log(np.mean(np.exp(-w - m)))))


def lane_bootstrap(arrs, stat, n_boot, seed):
    """arrs: dict of (n_meas, B) arrays, column b = one independent stream."""
    rng = np.random.default_rng(seed)
    B = next(iter(arrs.values())).shape[1]
    reps = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, B, B)
        reps[i] = stat({k: v[:, pick] for k, v in arrs.items()})
    return reps


def jackknife_lanes(per_lane, func):
    """per_lane: (B, k) per-lane means; func(mean_vector) -> scalar."""
    B = per_lane.shape[0]
    tot = per_lane.sum(axis=0)
    central = func(tot / B)
    loo = np.array([func((tot - per_lane[i]) / (B - 1)) for i in range(B)])
    err = math.sqrt((B - 1) / B * ((loo - loo.mean()) ** 2).sum())
    return float(central), float(err)


def xi_second(chi, f1, L):
    r = chi / f1 - 1.0
    return math.sqrt(max(r, 0.0)) / (2.0 * math.sin(math.pi / L))


# ------------------------------------------------------------------------- #
# flow container: snf_xy.flow.Flow with real accumulators, so complex SU(3)
# configurations work too (checked against fw.Flow in the selftest)
# ------------------------------------------------------------------------- #
class FlowC(torch.nn.Module):
    def __init__(self, action, couplings, layers):
        super().__init__()
        self.action = action
        self.couplings = list(couplings)
        self.layers = layers

    def forward(self, x, s0):
        B = x.shape[0]
        Q = torch.zeros(B, dtype=torch.float64, device=x.device)
        logJ = torch.zeros(B, dtype=torch.float64, device=x.device)
        for layer in self.layers:
            x, dQ, dlogJ = layer(x)
            Q = Q + dQ
            logJ = logJ + dlogJ
        st = self.action(x, self.couplings[-1])
        return x, st - s0 - Q - logJ, st, Q, logJ


# ------------------------------------------------------------------------- #
# group adapters
# ------------------------------------------------------------------------- #
class GroupU1:
    name, d = "u1", 1

    def __init__(self, L, device, n_or):
        from snf_xy.physics import XYAction
        from snf_xy.montecarlo import checkerboard_masks
        self.L, self.dev, self.n_or = L, device, n_or
        self.masks = checkerboard_masks(L, L, device, torch.float64)
        self._act = XYAction(2)

    def action(self, x, beta):
        return self._act(x, beta)

    @torch.no_grad()
    def update(self, cfgs, beta, device=None):
        from snf_xy.mc_local import metropolis_sweep, overrelax_sweep
        delta = min(math.pi, 2.0 / max(float(beta), 0.2))
        cfgs = metropolis_sweep(cfgs, beta, 1.0, delta, self.masks)
        for _ in range(self.n_or):
            cfgs = overrelax_sweep(cfgs, self.masks)
        return cfgs

    @torch.no_grad()
    def thermalize(self, B, beta, n_therm):
        from snf_xy.mc_local import local_thermalize
        return local_thermalize(B, self.L, beta, 1.0, self.dev, torch.float64,
                                n_therm=n_therm, n_or=self.n_or)

    def project(self, x):
        return x

    @torch.no_grad()
    def measure(self, x):
        L, V = self.L, self.L * self.L
        e = (torch.cos(x - torch.roll(x, -1, dims=1))
             + torch.cos(x - torch.roll(x, -1, dims=2))).sum(dim=(1, 2)) / (2.0 * V)
        z = torch.exp(1j * x)
        M0 = z.sum(dim=(1, 2))
        chi0 = (M0.conj() * M0).real / V
        f1 = torch.zeros_like(e)
        xr = torch.arange(L, device=x.device, dtype=torch.float64)
        ph = torch.exp(1j * 2.0 * math.pi * xr / L)
        for dim in (1, 2):
            view = [1, 1, 1]
            view[dim] = L
            Mk = (z * ph.view(view)).sum(dim=(1, 2))
            f1 = f1 + (Mk.conj() * Mk).real / V
        return {k: v.cpu().numpy() for k, v in
                {"e": e, "chi0": chi0, "f1": f1 / 2.0}.items()}

    def make_transport(self, seed):
        """O(2) stout transport on the nearest-neighbour staple: the same
        neighbourhood the SU(2)/SU(3) layers use, so the receptive field is
        matched (one learnable coupling per sublattice per layer)."""
        from snf_xy.smearing_o2 import XYStoutSmearingO2
        return XYStoutSmearingO2(self.L, self.L, 2, self.dev, torch.float64,
                                 smearing_steps=1, shells=("NN1",),
                                 rho_max_total=0.24, rho_init=1e-3)


class GroupSU2:
    name, d = "su2", 3

    def __init__(self, L, device, n_or):
        import pcm
        import wolff_su2 as ws
        self.pcm, self.ws = pcm, ws
        self.L, self.dev, self.n_or = L, device, n_or
        self.masks = ws.checkerboard_masks(L, L, device)

    def action(self, x, beta):
        return self.pcm.action(x, beta)

    @torch.no_grad()
    def update(self, cfgs, beta, device=None):
        delta = min(2.0, 1.24 / max(float(beta), 0.2))
        cfgs, _ = self.ws.metropolis_sweep(cfgs.clone(), beta, delta, self.masks)
        for _ in range(self.n_or):
            cfgs = self.ws.overrelax_sweep(cfgs)
        return cfgs

    @torch.no_grad()
    def thermalize(self, B, beta, n_therm):
        u = self.pcm.random_config(B, self.L, self.dev)
        n_ramp = max(1, n_therm // 2)
        sched = [0.4 + (beta - 0.4) * k / max(n_ramp - 1, 1)
                 for k in range(n_ramp)] + [beta] * (n_therm - n_ramp)
        for b in sched:
            u = self.update(u, b)
        return self.pcm.normalize_(u)

    def project(self, x):
        return self.pcm.normalize_(x)

    @torch.no_grad()
    def measure(self, x):
        return {"e": self.pcm.energy_density(x).cpu().numpy(),
                "chi0": self.pcm.chi_samples(x).cpu().numpy(),
                "f1": self.pcm.gmin_samples(x).cpu().numpy()}

    def make_transport(self, seed):
        import transport_su2 as t2
        gen = torch.Generator().manual_seed(seed)
        prof = t2.RQSProfile(n_bins=4, condition_on_rho=True, hidden=8)
        with torch.no_grad():
            for p in prof.net[0].parameters():
                p.copy_(0.5 * torch.randn(p.shape, generator=gen,
                                          dtype=torch.float64))
            prof.net[-1].weight.zero_()      # identity profile at init
            prof.net[-1].bias.zero_()
        return t2.GeodesicStapleTransportSU2(prof).to(self.dev)


class GroupSU3:
    name, d = "su3", 8

    def __init__(self, L, device, n_or):
        from su3 import pcm3, heatbath3 as hb
        import sun_fast_su3 as fs
        self.pcm3, self.hb, self.fs = pcm3, hb, fs
        self.L, self.dev, self.n_or = L, device, n_or
        self.masks = hb.bool_masks(L, L, device)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(SEED)
        self._since_proj = 0

    def action(self, x, beta):
        t = torch.zeros(x.shape[0], dtype=torch.float64, device=x.device)
        for dim in (1, 2):
            t = t + (x.conj() * torch.roll(x, -1, dims=dim)).real.sum(
                dim=(-2, -1)).sum(dim=(1, 2))
        return -(beta / 3.0) * t

    @torch.no_grad()
    def update(self, cfgs, beta, device=None):
        U = cfgs.clone()                       # heat-bath sweeps are in-place
        U, _ = self.hb.sweep(U, beta, self.masks, self.gen, n_or=self.n_or)
        self._since_proj += 1
        if self._since_proj >= 200:
            U = self.pcm3.project_su3(U)
            self._since_proj = 0
        return U

    @torch.no_grad()
    def thermalize(self, B, beta, n_therm):
        U, _ = self.hb.thermalize(B, self.L, beta, self.dev, self.gen,
                                  n_therm=n_therm, n_or=self.n_or)
        return U

    def project(self, x):
        return self.pcm3.project_su3(x)

    def measure(self, x):
        m = self.pcm3.measure(x)
        return {"e": m["e"], "chi0": m["chi0"], "f1": m["f1"]}

    def make_transport(self, seed):
        return self.fs.FastTransportSU3(self.dev, K=4, hidden=8, seed=seed)


GROUPS = {"u1": GroupU1, "su2": GroupSU2, "su3": GroupSU3}


def build_flow(group, betas, method, seed):
    from snf_xy.montecarlo import NED_update
    layers = torch.nn.ModuleList()
    for i, b in enumerate(betas):
        if method == "SNF":
            layers.append(group.make_transport(seed + 131 * i))
        layers.append(NED_update(group.action, b, group.update, group.dev))
    return FlowC(group.action, betas, layers)


# ------------------------------------------------------------------------- #
# exactness self-tests
# ------------------------------------------------------------------------- #
def selftest_container(group):
    """FlowC must reproduce snf_xy.flow.Flow exactly on real (u1) configs."""
    from snf_xy import flow as fw
    from snf_xy.montecarlo import NED_update
    betas = [0.5 + 0.02 * (i + 1) for i in range(4)]
    layers = torch.nn.ModuleList()
    for i, b in enumerate(betas):
        layers.append(group.make_transport(SEED + 77 + i))
        layers.append(NED_update(group.action, b, group.update, group.dev))
    with torch.no_grad():
        for lay in layers:
            if hasattr(lay, "raw"):
                lay.raw.copy_(0.6 * torch.randn(lay.raw.shape,
                                                dtype=torch.float64))
    fa, fb = fw.Flow(group.action, betas, layers), FlowC(group.action, betas, layers)
    x0 = group.thermalize(8, betas[0], 60)
    s0 = group.action(x0, 0.48)
    torch.manual_seed(123)
    with torch.no_grad():
        _, wa, *_ = fa(x0.clone(), s0)
    torch.manual_seed(123)
    with torch.no_grad():
        _, wb, *_ = fb(x0.clone(), s0)
    dmax = float((wa - wb).abs().max())
    log(f"  container vs snf_xy.flow.Flow: max|dW| = {dmax:.3e}")
    return {"max_abs_dW": dmax, "ok": dmax < 1e-10}


def selftest_transport_u1(group):
    """O(2) transport forward/inverse round-trip and log-Jacobian cancellation."""
    tr = group.make_transport(5)
    with torch.no_grad():
        tr.raw.copy_(0.8 * torch.randn(tr.raw.shape, dtype=torch.float64))
        x = group.thermalize(8, 0.8, 80)
        y, _, lj = tr(x.clone())
        xb, _, lji = tr.inverse(y.clone())
    rt = float((torch.remainder(xb - x + math.pi, 2 * math.pi)
                - math.pi).abs().max())
    cancel = float((lj + lji).abs().max())
    log(f"  u1 transport: roundtrip={rt:.2e} logJ_fwd+inv={cancel:.2e}")
    return {"roundtrip": rt, "logJ_cancel": cancel,
            "ok": rt < 1e-10 and cancel < 1e-9}


def selftest_transport_su2(group):
    tr = group.make_transport(5)
    gen = torch.Generator().manual_seed(4)
    with torch.no_grad():
        tr.profile.net[-1].weight.copy_(
            0.4 * torch.randn(tr.profile.net[-1].weight.shape, generator=gen,
                              dtype=torch.float64).to(group.dev))
        tr.profile.net[-1].bias.copy_(
            0.4 * torch.randn(tr.profile.net[-1].bias.shape, generator=gen,
                              dtype=torch.float64).to(group.dev))
        u = group.thermalize(8, 1.4, 80)
        v, _, lj = tr(u.clone())
        ub, _, lji = tr.inverse(v.clone())
    rt = float((ub - u).abs().max())
    cancel = float((lj + lji).abs().max())
    moved = float((v - u).abs().max())
    log(f"  su2 transport: roundtrip={rt:.2e} logJ_fwd+inv={cancel:.2e} "
        f"max|dU|={moved:.2e}")
    return {"roundtrip": rt, "logJ_cancel": cancel, "max_move": moved,
            "ok": rt < 1e-9 and cancel < 1e-8 and moved > 1e-3}


def selftest_transport_su3(group):
    """The fast layer must reproduce su3/transport_su3.py, and round-trip."""
    from su3 import transport_su3 as t3
    tr = group.make_transport(5)
    gen = torch.Generator().manual_seed(11)
    with torch.no_grad():
        tr.W2.copy_((0.35 * torch.randn(tr.W2.shape, dtype=torch.float64,
                                        generator=gen)).to(group.dev))
    p_cpu = {k: (v.detach().cpu() if torch.is_tensor(v) else v)
             for k, v in tr.params_dict().items()}
    U = group.thermalize(6, 4.2, 120)

    # differentiable action vs the package action
    dS = float((group.action(U, 1.7) - group.hb.action(U, 1.7)).abs().max())
    # closed-form angles vs torch.linalg.eig
    Ud = U.detach()
    Om_r, dv_r, _ = t3.su_polar(t3.staple_sum(Ud).cpu())
    P_r = Om_r.mH @ Ud.cpu()
    th_r = t3.sun_log_spectral(P_r)[1]
    Om_f, dv_f = group.fs.su_polar(t3.staple_sum(Ud))
    th_f = group.fs.su3_angles(Om_f.mH @ Ud)
    d_polar = float((Om_f.cpu() - Om_r).abs().max())
    d_ang = float((torch.sort(th_f.cpu(), -1).values
                   - torch.sort(th_r, -1).values).abs().max())
    # closed-form matrix power vs eigenvector reconstruction
    s = 0.83
    Xr, thr, V, Vinv = t3.sun_log_spectral(P_r)
    ref_pow = (V * torch.exp(1j * (s * thr).to(torch.complex128)).unsqueeze(-2)) @ Vinv
    sten = torch.full(th_f.shape[:-1], s, dtype=torch.float64, device=group.dev)
    d_pow = float((group.fs.su3_power(Om_f.mH @ Ud, th_f, sten).cpu()
                   - ref_pow).abs().max())
    # whole layer vs the reference implementation
    with torch.no_grad():
        Um, ljm = t3.transport_layer_forward(U.cpu(), p_cpu)
        Uf, _, ljf = tr(U)
    d_U = float((Uf.cpu() - Um).abs().max())
    d_lj = float((ljf.cpu() - ljm).abs().max())
    with torch.no_grad():
        Ub, _, lji = tr.inverse(Uf.clone())
    rt = float((Ub - U).abs().max())
    cancel = float((ljf + lji).abs().max())
    moved = float((Uf - U).abs().max())
    ok = (dS < 1e-9 and d_polar < 1e-11 and d_ang < 1e-10 and d_pow < 1e-11
          and d_U < 1e-11 and d_lj < 1e-9 and rt < 1e-9 and cancel < 1e-8
          and moved > 1e-3)
    log(f"  su3 fast transport: |dS|={dS:.2e} |dOmega|={d_polar:.2e} "
        f"|dtheta|={d_ang:.2e} |dP^s|={d_pow:.2e} |dU|={d_U:.2e} "
        f"|dlogJ|={d_lj:.2e} roundtrip={rt:.2e} logJcancel={cancel:.2e} "
        f"max|move|={moved:.2e}")
    return {"dS": dS, "d_su_polar": d_polar, "d_angles": d_ang,
            "d_power": d_pow, "d_layer_U": d_U, "d_layer_logJ": d_lj,
            "roundtrip": rt, "logJ_cancel": cancel, "max_move": moved,
            "ok": ok}


def stage_selftest(group, res, P):
    out = {}
    if group.name == "u1":
        out["container"] = selftest_container(group)
        out["transport"] = selftest_transport_u1(group)
    elif group.name == "su2":
        out["transport"] = selftest_transport_su2(group)
    else:
        out["transport"] = selftest_transport_su3(group)
    res["selftest"] = out
    if not all(v["ok"] for v in out.values()):
        raise SystemExit(f"selftest FAILED for {group.name}: "
                         + json.dumps(out, default=float))
    return res


# ------------------------------------------------------------------------- #
# equilibrium runs
# ------------------------------------------------------------------------- #
@torch.no_grad()
def equilibrium_run(group, beta, B, n_therm, n_meas, gap, seed, tag=""):
    torch.manual_seed(seed)
    if hasattr(group, "gen"):
        group.gen.manual_seed(seed)
    t0 = time.time()
    pool = group.thermalize(B, beta, n_therm)
    acc = {k: np.zeros((n_meas, B)) for k in ("e", "chi0", "f1")}
    for i in range(n_meas):
        for _ in range(gap):
            pool = group.update(pool, beta)
        if (i + 1) % 200 == 0:
            pool = group.project(pool)
        m = group.measure(pool)
        for k in acc:
            acc[k][i] = m[k]
        if (i + 1) % max(1, n_meas // 3) == 0:
            log(f"    [{group.name} b={beta:.3f}{tag}] {i+1}/{n_meas} "
                f"({time.time()-t0:.0f}s)")
    lane = np.stack([acc["e"].mean(0), acc["chi0"].mean(0), acc["f1"].mean(0)],
                    axis=1)
    L = group.L
    cE, eE = jackknife_lanes(lane, lambda m: m[0])
    cX, eX = jackknife_lanes(lane, lambda m: m[1])
    cXi, eXi = jackknife_lanes(lane, lambda m: xi_second(m[1], m[2], L))
    return {"beta": float(beta), "B": B, "n_therm": n_therm, "n_meas": n_meas,
            "gap": gap, "E": cE, "E_err": eE, "chi": cX, "chi_err": eX,
            "xi": cXi, "xi_err": eXi, "xi_over_L": cXi / L,
            "seconds": round(time.time() - t0, 1)}, acc


def loglin_interp(bs, xis, target):
    bs, ln = np.asarray(bs, float), np.log(np.asarray(xis, float))
    lt, order = math.log(target), np.argsort(np.asarray(bs, float))
    bs, ln = bs[order], ln[order]
    for i in range(len(bs) - 1):
        if (ln[i] - lt) * (ln[i + 1] - lt) <= 0:
            f = (lt - ln[i]) / (ln[i + 1] - ln[i])
            return float(bs[i] + f * (bs[i + 1] - bs[i]))
    i = 0 if lt < ln[0] else len(bs) - 2
    sl = (ln[i + 1] - ln[i]) / (bs[i + 1] - bs[i])
    return float(bs[i] + (lt - ln[i]) / sl)


def stage_prescan(group, res, P, smoke):
    """Locate (beta0, beta_t) with xi_2nd(beta_t)/L ~ target and
    xi_2nd(beta_t)/xi_2nd(beta0) ~ 3, measured at the production L."""
    g = group.name
    xi_t = P["xi_over_L_target"] * P["L"]
    xi_0 = xi_t / P["xi_ratio_target"]
    n_th = (SMOKE_PRE_THERM if smoke else PRE_THERM)[g]
    Bpre = (SMOKE_PRE_B if smoke else PRE_B)[g]
    seed = SEED + STAGE_ID["prescan"] * 1000 + GROUP_ID[g]
    pts = []

    def short(beta, tag):
        r, _ = equilibrium_run(group, beta, Bpre, n_th, P["pre_meas"],
                               P["pre_gap"], seed, tag)
        log(f"  prescan {g} beta={beta:.3f}: xi={r['xi']:.3f}({r['xi_err']:.3f})"
            f"  xi/L={r['xi_over_L']:.3f}  E={r['E']:.5f}")
        pts.append(r)
        return r

    ws = WINDOW_SEED[g]
    if g == "u1":
        for b in ws["bt_cands"]:
            short(b, " bt-cand")
        bt = loglin_interp([p["beta"] for p in pts], [p["xi"] for p in pts], xi_t)
        bt = round(min(max(bt, ws["bt_lo"]), ws["bt_hi"]), 3)
        pts0 = []
        for b in ws["b0_cands"]:
            r, _ = equilibrium_run(group, b, Bpre, n_th, P["pre_meas"],
                                   P["pre_gap"], seed + 7, " b0-cand")
            log(f"  prescan {g} beta={b:.3f}: xi={r['xi']:.3f}({r['xi_err']:.3f})")
            pts0.append(r)
        b0 = loglin_interp([p["beta"] for p in pts0],
                           [p["xi"] for p in pts0], xi_0)
        b0 = round(min(max(b0, 0.30), bt - 0.15), 3)
        pts += pts0
    else:
        r = short(ws["bt_seed"], " bt-seed")
        shift = math.log(xi_t / max(r["xi"], 1e-6)) / ws["slope"]
        shift = max(-ws["bt_clamp"], min(ws["bt_clamp"], shift))
        bt = round(min(max(ws["bt_seed"] + shift, ws["bt_lo"]), ws["bt_hi"]), 3)
        b0 = round(bt - math.log(P["xi_ratio_target"]) / ws["slope"], 3)
        r0 = short(b0, " b0-check")
        log(f"  {g}: beta_t {ws['bt_seed']} -> {bt}, beta0 = {b0} "
            f"(xi ratio measured {r['xi'] / max(r0['xi'], 1e-9):.2f})")

    gap = bt - b0
    betas = [b0 + (i + 1) * gap / P["n_step"] for i in range(P["n_step"])]
    res["prescan"] = {"points": pts, "beta0": b0, "beta_t": bt}
    res["window"] = {
        "beta0": b0, "beta_t": bt, "gap": gap, "betas": betas,
        "criterion": (
            "xi_2nd(beta_t)/L ~ %.2f measured at the production L = %d, and "
            "xi_2nd(beta_t)/xi_2nd(beta0) ~ %.1f, so the three anneals cross a "
            "comparable stretch of correlation length at a comparable "
            "endpoint xi/L. Volume, protocol, architecture class and training "
            "budget are matched exactly; per-degree-of-freedom accuracy is not "
            "and cannot be."
            % (P["xi_over_L_target"], P["L"], P["xi_ratio_target"]))}
    log(f"  window {g}: beta0={b0} -> beta_t={bt} (gap {gap:.3f}, "
        f"{P['n_step']} steps)")
    return res


def stage_ref(group, res, P, smoke):
    cfg = SMOKE_REF if smoke else REF_CFG[group.name]
    seed = SEED + STAGE_ID["ref"] * 1000 + GROUP_ID[group.name]
    bt = res["window"]["beta_t"]
    r, raw = equilibrium_run(group, bt, cfg["B"], cfg["n_therm"], cfg["n_meas"],
                             cfg["gap"], seed, " ref")
    np.savez_compressed(os.path.join(OUT_DIR, f"ref_{group.name}{_SFX}.npz"), **raw)
    res["ref"] = r
    log(f"  ref {group.name}: E={r['E']:.6f}({r['E_err']:.6f}) "
        f"chi={r['chi']:.4f}({r['chi_err']:.4f}) xi={r['xi']:.3f}"
        f"({r['xi_err']:.3f}) xi/L={r['xi_over_L']:.4f}")
    return res


def stage_ti(group, res, P, smoke):
    """Delta F over the anneal ladder by thermodynamic integration.

    All three actions are linear in beta, so dF/dbeta = <dS/dbeta>_beta =
    <S(x, beta = 1)>_beta.  Composite Simpson over the n_step+1 equally
    spaced nodes (n_step even); the B pool entries are independent chains,
    so the error is a delete-one-lane jackknife of the whole quadrature.
    """
    g = group.name
    seed = SEED + STAGE_ID["ti"] * 1000 + GROUP_ID[g]
    torch.manual_seed(seed)
    if hasattr(group, "gen"):
        group.gen.manual_seed(seed)
    w = res["window"]
    nodes = [w["beta0"]] + list(w["betas"])
    n = len(nodes) - 1
    B = P["batch"]
    t0 = time.time()
    pool = group.thermalize(B, w["beta0"],
                            (SMOKE_PRE_THERM if smoke else PRE_THERM)[g])
    per_lane = np.zeros((len(nodes), B))
    with torch.no_grad():
        for k, b in enumerate(nodes):
            for _ in range(P["ti_therm"]):
                pool = group.update(pool, b)
            acc = torch.zeros(B, dtype=torch.float64, device=pool.device)
            for _ in range(P["ti_meas"]):
                pool = group.update(pool, b)
                acc += group.action(pool, 1.0)
            pool = group.project(pool)
            per_lane[k] = (acc / P["ti_meas"]).cpu().numpy()
            if (k + 1) % 8 == 0:
                log(f"    [ti {g}] node {k+1}/{len(nodes)} ({time.time()-t0:.0f}s)")
    h = (nodes[-1] - nodes[0]) / n
    wts = np.ones(len(nodes))
    wts[1:-1:2], wts[2:-1:2] = 4.0, 2.0
    wts *= h / 3.0
    dF_lane = per_lane.T @ wts
    dF, dF_err = jackknife_lanes(dF_lane[:, None], lambda m: m[0])
    res["ti"] = {"nodes": nodes, "dF_TI": dF, "dF_TI_err": dF_err,
                 "dSdbeta_mean": per_lane.mean(axis=1).tolist(),
                 "ti_therm": P["ti_therm"], "ti_meas": P["ti_meas"],
                 "seconds": round(time.time() - t0, 1)}
    log(f"  ti {g}: dF_TI = {dF:.4f} +- {dF_err:.4f}")
    return res


# ------------------------------------------------------------------------- #
# evaluation
# ------------------------------------------------------------------------- #
@torch.no_grad()
def collect_eval(group, flow, pool, beta0, P, tag):
    n_meas, B = P["eval_n_meas"], pool.shape[0]
    W = np.empty((n_meas, B))
    obs = {k: np.empty((n_meas, B)) for k in ("e", "chi0", "f1")}
    t0 = time.time()
    for i in range(n_meas):
        for _ in range(P["refresh_sweeps"]):
            pool = group.update(pool, beta0)
        if (i + 1) % 32 == 0:
            pool = group.project(pool)
        x = pool.clone()
        xo, w, st, Q, logJ = flow(x, group.action(x, beta0))
        W[i] = w.cpu().numpy()
        m = group.measure(xo)
        for k in obs:
            obs[k][i] = m[k]
        if (i + 1) % max(1, n_meas // 3) == 0:
            log(f"    [eval {tag}] {i+1}/{n_meas} ({time.time()-t0:.0f}s)")
    return W, obs, pool, time.time() - t0


def summarize_eval(group, W, obs, res, P, method):
    V, d = group.L * group.L, group.d
    dF_ti, dF_ti_err = res["ti"]["dF_TI"], res["ti"]["dF_TI_err"]
    arrs = {"W": W, **obs}
    seed = SEED + 900 + GROUP_ID[group.name]

    def rw(a, key):
        w = a["W"].ravel()
        ww = np.exp(-(w - w.min()))
        return float((ww * a[key].ravel()).sum() / ww.sum())

    def m1(a):
        return float(np.mean(np.exp(-(a["W"].ravel() - dF_ti))))

    stats = {
        "W_var": lambda a: float(a["W"].var()),
        "W_mean": lambda a: float(a["W"].mean()),
        "ESS_frac": lambda a: ess_from_W(a["W"]),
        "dF_hat": lambda a: dF_hat_from_W(a["W"]),
        "m1_jarzynski": m1,
        "E_rw": lambda a: rw(a, "e"),
        "chi_rw": lambda a: rw(a, "chi0"),
        "xi_rw": lambda a: xi_second(rw(a, "chi0"), rw(a, "f1"), group.L),
    }
    out = {"n_samples": int(W.size), "n_lanes": int(W.shape[1]),
           "n_meas": int(W.shape[0])}
    reps_store = {}
    for ik, k in enumerate(sorted(stats)):
        reps = lane_bootstrap(arrs, stats[k], P["n_boot"], seed + 13 * ik)
        out[k] = stats[k](arrs)
        out[k + "_err"] = float(reps.std(ddof=1))
        reps_store[k] = reps
    out["epsbar2"] = out["W_var"] / (V * d)
    out["epsbar2_err"] = out["W_var_err"] / (V * d)
    reps_store["epsbar2"] = reps_store["W_var"] / (V * d)
    out["dF_TI"], out["dF_TI_err"] = dF_ti, dF_ti_err
    out["jarzynski_pull"] = (out["dF_hat"] - dF_ti) / math.sqrt(
        out["dF_hat_err"] ** 2 + dF_ti_err ** 2)
    out["m1_pull"] = (out["m1_jarzynski"] - 1.0) / max(out["m1_jarzynski_err"], 1e-12)
    out["boot_replicas"] = {k: reps_store[k].tolist()
                            for k in ("W_var", "epsbar2", "m1_jarzynski")}
    np.savez_compressed(
        os.path.join(OUT_DIR, f"W_{group.name}_{method}{_SFX}.npz"), W=W, **obs)
    return out


def stage_eval(group, res, P, method, pool, flow=None):
    seed = SEED + STAGE_ID["ne" if method == "NE" else "snf"] * 1000 \
        + GROUP_ID[group.name]
    torch.manual_seed(seed)
    if hasattr(group, "gen"):
        group.gen.manual_seed(seed)
    if flow is None:
        flow = build_flow(group, res["window"]["betas"], "NE", seed)
    W, obs, pool, dt = collect_eval(group, flow, pool, res["window"]["beta0"],
                                    P, f"{group.name} {method}")
    s = summarize_eval(group, W, obs, res, P, method)
    s["seconds"] = round(dt, 1)
    res[method] = s
    log(f"  {method} {group.name}: var(W)={s['W_var']:.4f}({s['W_var_err']:.4f}) "
        f"mean(W)={s['W_mean']:.4f} ESS={s['ESS_frac']:.4f} "
        f"epsbar2={s['epsbar2']:.3e} dF_hat={s['dF_hat']:.4f} "
        f"(TI {s['dF_TI']:.4f}) m1={s['m1_jarzynski']:.4f}"
        f"({s['m1_jarzynski_err']:.4f})")
    return res, pool


def stage_train(group, res, P, pool):
    torch.manual_seed(SEED_TRAIN)              # identical across groups
    if hasattr(group, "gen"):
        group.gen.manual_seed(SEED_TRAIN)
    flow = build_flow(group, res["window"]["betas"], "SNF", SEED_TRAIN)
    n_par = sum(p.numel() for p in flow.parameters() if p.requires_grad)
    opt = torch.optim.Adam(flow.parameters(), lr=P["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=P["eras"] * P["epochs"], eta_min=P["lr"] * P["lr_min_frac"])
    ck = os.path.join(OUT_DIR, f"ckpt_{group.name}{_SFX}.pt")
    history, era0, n_skip = [], 0, 0
    if os.path.exists(ck):
        st = torch.load(ck, map_location=group.dev, weights_only=False)
        flow.load_state_dict(st["flow"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        history, era0, n_skip = st["history"], st["era"], st.get("n_skip", 0)
        log(f"  train {group.name}: resumed at era {era0}/{P['eras']}")
    beta0 = res["window"]["beta0"]
    t0 = time.time()
    for era in range(era0, P["eras"]):
        losses, wvar = [], float("nan")
        for _ in range(P["epochs"]):
            for _ in range(P["refresh_sweeps"]):
                pool = group.update(pool, beta0)
            x = pool.clone()
            s0 = group.action(x, beta0).detach()
            opt.zero_grad(set_to_none=True)
            xo, w, st_, Q, logJ = flow(x, s0)
            loss = w.mean()
            if P["var_reg"] > 0.0:
                loss = loss + P["var_reg"] * w.var()
            if not torch.isfinite(loss):
                n_skip += 1
                sched.step()
                continue
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(flow.parameters(), P["clip"])
            if torch.isfinite(gn):
                opt.step()
            else:
                n_skip += 1
            sched.step()
            losses.append(float(w.mean().detach().cpu()))
            wvar = float(w.detach().var().cpu())
        history.append({"era": era, "W_mean": float(np.mean(losses)) if losses
                        else None, "W_var": wvar,
                        "lr": float(opt.param_groups[0]["lr"]),
                        "t_s": round(time.time() - t0, 1)})
        torch.save({"flow": flow.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "history": history,
                    "era": era + 1, "n_skip": n_skip}, ck)
        res["train"] = {"history": history, "param_count": int(n_par),
                        "param_count_per_layer": int(n_par / P["n_step"]),
                        "n_skipped_steps": n_skip, "done_eras": era + 1,
                        "seed": SEED_TRAIN, "var_reg": P["var_reg"],
                        "seconds": round(time.time() - t0, 1)}
        save_json(results_path(group.name), res)
        log(f"    [train {group.name}] era {era+1}/{P['eras']} "
            f"W_mean={history[-1]['W_mean']:.4f} varW={wvar:.4f} "
            f"({time.time()-t0:.0f}s)")
    res["train"]["W_mean_first_era"] = history[0]["W_mean"] if history else None
    res["train"]["W_mean_last_era"] = history[-1]["W_mean"] if history else None
    return res, pool, flow


# ------------------------------------------------------------------------- #
# runner
# ------------------------------------------------------------------------- #
def run_group(gname, stage, device, smoke, min_free_mib, max_vram_mib, over):
    P = dict(PROTOCOL)
    if smoke:
        P.update(SMOKE_PATCH)
    P.update({k: v for k, v in over.items() if v is not None})
    res = load_results(gname)
    res["protocol"] = P
    res["smoke"] = smoke
    status = res.setdefault("stage_status", {})

    from snf_xy.vram_gate import wait_for_vram
    dev = device
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("CUDA not available in this interpreter")
        if not wait_for_vram(min_free_mib=min_free_mib, poll_s=30, timeout_s=10800):
            raise SystemExit("VRAM gate never opened")
        total = torch.cuda.get_device_properties(0).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction(min(1.0, max_vram_mib / total))
        torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float64)
    log(f"=== group={gname} stage={stage} device={dev} smoke={smoke} "
        f"L={P['L']} n_step={P['n_step']} batch={P['batch']} ===")

    group = GROUPS[gname](P["L"], dev, P["n_or"])
    stages = STAGE_ORDER if stage == "all" else [stage]
    pool, trained_flow = None, None

    def fresh_pool(tag):
        th = (SMOKE_PRE_THERM if smoke else PRE_THERM)[gname]
        sd = SEED + 555 + GROUP_ID[gname] + 17 * STAGE_ID.get(tag, 0)
        torch.manual_seed(sd)
        if hasattr(group, "gen"):
            group.gen.manual_seed(sd)
        log(f"  thermalizing prior pool at beta0={res['window']['beta0']} "
            f"({th} sweeps, B={P['batch']})")
        return group.thermalize(P["batch"], res["window"]["beta0"], th)

    for st in stages:
        if status.get(st) == "done":
            log(f"  stage {st}: done already, skipping")
            continue
        t0 = time.time()
        if st == "selftest":
            res = stage_selftest(group, res, P)
        elif st == "prescan":
            res = stage_prescan(group, res, P, smoke)
        elif st == "ref":
            res = stage_ref(group, res, P, smoke)
        elif st == "ti":
            res = stage_ti(group, res, P, smoke)
        elif st == "ne":
            res, pool = stage_eval(group, res, P, "NE", fresh_pool("ne"))
        elif st == "train":
            res, pool, trained_flow = stage_train(group, res, P, fresh_pool("train"))
        elif st == "snf":
            if trained_flow is None:
                trained_flow = build_flow(group, res["window"]["betas"], "SNF",
                                          SEED_TRAIN)
                stt = torch.load(os.path.join(OUT_DIR, f"ckpt_{gname}{_SFX}.pt"),
                                 map_location=dev, weights_only=False)
                trained_flow.load_state_dict(stt["flow"])
            res, pool = stage_eval(group, res, P, "SNF", fresh_pool("snf"),
                                   flow=trained_flow)
        status[st] = "done"
        res["resources"][st] = mem_snapshot(dev)
        res["resources"][st]["wall_s"] = round(time.time() - t0, 1)
        save_json(results_path(gname), res)
        log(f"  stage {st} done in {res['resources'][st]['wall_s']}s; peak VRAM "
            f"{res['resources'][st].get('peak_vram_alloc_mib')} MiB, host RAM "
            f"{res['resources'][st].get('peak_host_ram_mib')} MiB")
    log(f"=== group {gname} complete ===")


# ------------------------------------------------------------------------- #
# cost probe (no GPU torch.linalg.eig anywhere)
# ------------------------------------------------------------------------- #
def bench(gname, device, P):
    from snf_xy.vram_gate import wait_for_vram
    if device.startswith("cuda") and not wait_for_vram(6000, 30, 1800):
        raise SystemExit("vram gate closed")
    torch.set_default_dtype(torch.float64)
    torch.cuda.reset_peak_memory_stats()
    group = GROUPS[gname](P["L"], device, P["n_or"])
    beta = {"u1": 1.0, "su2": 1.64, "su3": 4.55}[gname]

    def tm(fn, n=3):
        fn()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t0) / n * 1e3

    x = group.thermalize(P["batch"], beta, 100)
    out = {"kernel_sweep_ms": tm(lambda: group.update(x, beta))}
    tr = group.make_transport(1)
    out["transport_layer_ms"] = tm(lambda: tr(x.clone()))
    betas = [beta] * P["n_step"]
    fl_ne = build_flow(group, betas, "NE", 1)
    fl_sn = build_flow(group, betas, "SNF", 1)
    s0 = group.action(x, beta)
    with torch.no_grad():
        out["flow_NE_pass_s"] = tm(lambda: fl_ne(x.clone(), s0), n=1) / 1e3
        out["flow_SNF_pass_s"] = tm(lambda: fl_sn(x.clone(), s0), n=1) / 1e3

    def train_step():
        xo, w, *_ = fl_sn(x.clone(), s0)
        w.mean().backward()
        fl_sn.zero_grad(set_to_none=True)
    out["train_step_s"] = tm(train_step, n=1) / 1e3
    out["n_params"] = sum(p.numel() for p in fl_sn.parameters())
    out["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    est = (P["eras"] * P["epochs"] * out["train_step_s"]
           + P["eval_n_meas"] * (out["flow_NE_pass_s"] + out["flow_SNF_pass_s"])
           + (P["n_step"] + 1) * (P["ti_therm"] + P["ti_meas"])
           * out["kernel_sweep_ms"] / 1e3)
    out["estimated_core_stages_s"] = round(est, 1)
    log(f"bench {gname}: " + json.dumps(out, indent=1))
    path = os.path.join(OUT_DIR, f"bench_{gname}.json")
    save_json(path, out)
    return out


# ------------------------------------------------------------------------- #
# merge, table, figure
# ------------------------------------------------------------------------- #
def merge_and_figure(make_fig=True):
    groups = ["u1", "su2", "su3"]
    R = {}
    for g in groups:
        if not os.path.exists(results_path(g)):
            log(f"merge: {results_path(g)} missing")
            return None
        R[g] = load_results(g)

    P0 = R["u1"]["protocol"]
    V = P0["L"] ** 2
    M = {"L": P0["L"], "V": V, "n_step": P0["n_step"], "batch": P0["batch"],
         "n_or": P0["n_or"], "d": GROUP_D, "seed_train": SEED_TRAIN,
         "windows": {}, "pull_table": [], "jarzynski": [], "epsbar2": {},
         "ratios": {}, "variance_reduction": {}, "params": {},
         "train_endpoints": {}, "resources": {}, "selftests": {},
         "criterion": R["u1"]["window"]["criterion"]}

    for g in groups:
        r = R[g]
        xi0 = next((p["xi"] for p in r["prescan"]["points"]
                    if abs(p["beta"] - r["window"]["beta0"]) < 1e-9), None)
        M["windows"][g] = {
            "beta0": r["window"]["beta0"], "beta_t": r["window"]["beta_t"],
            "gap": r["window"]["gap"],
            "xi_beta_t": r["ref"]["xi"], "xi_beta_t_err": r["ref"]["xi_err"],
            "xi_over_L": r["ref"]["xi_over_L"], "xi_beta0_prescan": xi0,
            "xi_ratio": (r["ref"]["xi"] / xi0) if xi0 else None}
        M["params"][g] = {"total": r["train"]["param_count"],
                          "per_layer": r["train"]["param_count_per_layer"]}
        M["resources"][g] = r.get("resources")
        M["selftests"][g] = r.get("selftest")
        M["train_endpoints"][g] = {
            "W_mean_era0": r["train"].get("W_mean_first_era"),
            "W_mean_final_era": r["train"].get("W_mean_last_era"),
            "W_mean_NE_eval": r["NE"]["W_mean"],
            "W_mean_NE_eval_err": r["NE"]["W_mean_err"],
            "W_mean_SNF_eval": r["SNF"]["W_mean"],
            "W_mean_SNF_eval_err": r["SNF"]["W_mean_err"],
            "dF_TI": r["ti"]["dF_TI"], "dF_TI_err": r["ti"]["dF_TI_err"]}

        for meth in ("NE", "SNF"):
            e = r[meth]
            for obs, key in (("E", "E_rw"), ("chi", "chi_rw"), ("xi", "xi_rw")):
                mine, err = e[key], e[key + "_err"]
                refv, referr = r["ref"][obs], r["ref"][obs + "_err"]
                M["pull_table"].append(
                    {"group": g, "method": meth, "obs": obs, "value": mine,
                     "err": err, "ref": refv, "ref_err": referr,
                     "pull": (mine - refv) / math.sqrt(err ** 2 + referr ** 2)})
            M["jarzynski"].append(
                {"group": g, "method": meth, "dF_hat": e["dF_hat"],
                 "dF_hat_err": e["dF_hat_err"], "dF_TI": e["dF_TI"],
                 "dF_TI_err": e["dF_TI_err"], "dF_pull": e["jarzynski_pull"],
                 "m1": e["m1_jarzynski"], "m1_err": e["m1_jarzynski_err"],
                 "m1_pull": e["m1_pull"]})
            M["epsbar2"].setdefault(g, {})[meth] = {
                k: e[k] for k in ("epsbar2", "epsbar2_err", "W_var",
                                  "W_var_err", "W_mean", "W_mean_err",
                                  "ESS_frac", "ESS_frac_err")}

        vn = np.array(r["NE"]["boot_replicas"]["W_var"])
        vs = np.array(r["SNF"]["boot_replicas"]["W_var"])
        M["variance_reduction"][g] = {
            "value": r["NE"]["W_var"] / r["SNF"]["W_var"],
            "err": float((vn / vs).std(ddof=1))}

    for meth in ("NE", "SNF"):
        M["ratios"][meth] = {}
        e1 = np.array(R["u1"][meth]["boot_replicas"]["epsbar2"])
        for g in ("su2", "su3"):
            eg = np.array(R[g][meth]["boot_replicas"]["epsbar2"])
            n = min(len(e1), len(eg))
            M["ratios"][meth][f"{g}_over_u1"] = {
                "value": R[g][meth]["epsbar2"] / R["u1"][meth]["epsbar2"],
                "err": float((eg[:n] / e1[:n]).std(ddof=1)),
                "rawvar_ratio": R[g][meth]["W_var"] / R["u1"][meth]["W_var"]}

    save_json(os.path.join(HERE, "results_sun_demo.json"), M)
    log("merged -> sun_demo/results_sun_demo.json")
    print_tables(M)
    if make_fig:
        make_figure(M)
    return M


def print_tables(M):
    print("\n=== windows (measured at L = %d) ===" % M["L"])
    print(f"{'grp':>5} {'beta0':>7} {'beta_t':>7} {'xi(b0)':>8} {'xi(bt)':>14} "
          f"{'xi/L':>7} {'ratio':>6}")
    for g in ("u1", "su2", "su3"):
        w = M["windows"][g]
        print(f"{g:>5} {w['beta0']:>7.3f} {w['beta_t']:>7.3f} "
              f"{(w['xi_beta0_prescan'] or float('nan')):>8.3f} "
              f"{w['xi_beta_t']:>8.3f}({w['xi_beta_t_err']:.3f}) "
              f"{w['xi_over_L']:>7.3f} {(w['xi_ratio'] or float('nan')):>6.2f}")

    print("\n=== Jarzynski: <exp(-(W - dF_TI))> must be 1 ===")
    print(f"{'grp':>5} {'meth':>5} {'dF_hat':>18} {'dF_TI':>18} {'pull':>7} "
          f"{'m1':>16} {'pull':>7}")
    for r in M["jarzynski"]:
        print(f"{r['group']:>5} {r['method']:>5} "
              f"{r['dF_hat']:>11.4f}({r['dF_hat_err']:.4f}) "
              f"{r['dF_TI']:>11.4f}({r['dF_TI_err']:.4f}) {r['dF_pull']:>+7.2f} "
              f"{r['m1']:>9.4f}({r['m1_err']:.4f}) {r['m1_pull']:>+7.2f}")

    print("\n=== unbiasedness: reweighted vs equilibrium reference ===")
    print(f"{'grp':>5} {'meth':>5} {'obs':>4} {'flow':>20} {'reference':>20} "
          f"{'pull':>7}")
    for r in M["pull_table"]:
        print(f"{r['group']:>5} {r['method']:>5} {r['obs']:>4} "
              f"{r['value']:>12.6f}({r['err']:.6f}) "
              f"{r['ref']:>12.6f}({r['ref_err']:.6f}) {r['pull']:>+7.2f}")

    print("\n=== epsbar^2 = var(W)/(V d) ===")
    print(f"{'grp':>5} {'meth':>5} {'var(W)':>18} {'epsbar^2':>20} {'ESS':>16}")
    for g in ("u1", "su2", "su3"):
        for meth in ("NE", "SNF"):
            e = M["epsbar2"][g][meth]
            print(f"{g:>5} {meth:>5} {e['W_var']:>11.4f}({e['W_var_err']:.4f}) "
                  f"{e['epsbar2']:>12.3e}({e['epsbar2_err']:.1e}) "
                  f"{e['ESS_frac']:>9.4f}({e['ESS_frac_err']:.4f})")

    print("\n=== ratios of epsbar^2 to U(1) (conjecture: ~1) ===")
    for meth in ("NE", "SNF"):
        for k, v in M["ratios"][meth].items():
            print(f"  {meth:>4} {k:>14}: {v['value']:.3f} +- {v['err']:.3f}"
                  f"   [raw var(W) ratio {v['rawvar_ratio']:.3f}]")

    print("\n=== variance reduction var(W)_NE / var(W)_SNF ===")
    for g in ("u1", "su2", "su3"):
        v = M["variance_reduction"][g]
        print(f"  {g:>5}: {v['value']:.3f} +- {v['err']:.3f}")

    print("\n=== mean W before / after training ===")
    for g in ("u1", "su2", "su3"):
        t = M["train_endpoints"][g]
        print(f"  {g:>5}: era0 {t['W_mean_era0']:.3f} -> final era "
              f"{t['W_mean_final_era']:.3f}; eval NE "
              f"{t['W_mean_NE_eval']:.3f}({t['W_mean_NE_eval_err']:.3f}) "
              f"SNF {t['W_mean_SNF_eval']:.3f}({t['W_mean_SNF_eval_err']:.3f}) "
              f"| dF_TI {t['dF_TI']:.3f}")


def make_figure(M):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    groups = ["u1", "su2", "su3"]
    dv = [GROUP_D[g] for g in groups]
    xs = np.arange(3)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.7))

    for meth, mk, col, dx, lab in (("NE", "o", "#555555", -0.09, "NE (identity transport)"),
                                   ("SNF", "s", "#1f77b4", +0.09, "SNF (trained transport)")):
        y = [M["epsbar2"][g][meth]["epsbar2"] for g in groups]
        ye = [M["epsbar2"][g][meth]["epsbar2_err"] for g in groups]
        ax.errorbar(xs + dx, y, yerr=ye, fmt=mk, ms=4.5, capsize=2.5, lw=1.0,
                    color=col, label=lab)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{GROUP_LABEL[g]}\n$d={d}$" for g, d in zip(groups, dv)])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel(r"$\bar\epsilon^{\,2}=\mathrm{var}(W)/(V\,d)$")
    ax.text(0.02, 0.97, "(a)", transform=ax.transAxes, ha="left", va="top")
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    ax.grid(True, which="both", alpha=0.2, lw=0.4)

    y = [M["variance_reduction"][g]["value"] for g in groups]
    ye = [M["variance_reduction"][g]["err"] for g in groups]
    ax2.bar(xs, y, 0.55, yerr=ye, capsize=3, color="#1f77b4", alpha=0.8,
            edgecolor="#12496f", lw=0.6)
    ax2.axhline(1.0, color="k", lw=0.6, ls="--")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{GROUP_LABEL[g]}\n$d={d}$" for g, d in zip(groups, dv)])
    ax2.set_xlim(-0.5, 2.5)
    ax2.set_ylabel(r"$\mathrm{var}(W)_{\mathrm{NE}}/\mathrm{var}(W)_{\mathrm{SNF}}$")
    ax2.text(0.02, 0.97, "(b)", transform=ax2.transAxes, ha="left", va="top")
    ax2.grid(True, axis="y", alpha=0.2, lw=0.4)

    fig.tight_layout()
    pdf = os.path.join(HERE, "fig_sun_demo.pdf")
    fig.savefig(pdf)
    fig.savefig(os.path.join(HERE, "fig_sun_demo.png"), dpi=300)
    plt.close(fig)

    cap = [
        "fig_sun_demo.pdf / fig_sun_demo.png",
        "generated by sun_demo/train_sun_demo.py --merge on "
        + time.strftime("%Y-%m-%d %H:%M:%S"),
        "",
        "(a) Work variance per degree of freedom, epsbar^2 = var(W)/(V d), with",
        "    d = 1, 3, 8 the dimension of the U(1), SU(2), SU(3) group manifold,",
        f"    V = {M['V']} (L = {M['L']}), n_step = {M['n_step']} matched anneal steps,",
        "    batch = %d, %d overrelaxation sweeps per step. Grey circles: the"
        % (M["batch"], M["n_or"]),
        "    non-equilibrium baseline (transport set to the identity). Blue squares:",
        "    the trained equivariant geodesic transport. Error bars are bootstrap",
        "    over independent prior streams.",
        "(b) Variance-reduction factor var(W)_NE / var(W)_SNF of the trained",
        "    transport, per group; the dashed line is no reduction.",
        "",
        "Anneal windows (beta0 -> beta_t; xi_2nd at beta_t measured at this L):",
    ]
    for g in groups:
        w = M["windows"][g]
        cap.append(f"  {GROUP_LABEL[g]:>6}: {w['beta0']:.3f} -> {w['beta_t']:.3f}"
                   f"   xi = {w['xi_beta_t']:.3f}({w['xi_beta_t_err']:.3f})"
                   f"   xi/L = {w['xi_over_L']:.3f}")
    cap += ["", "epsbar^2 ratios to U(1):"]
    for meth in ("NE", "SNF"):
        for k, v in M["ratios"][meth].items():
            cap.append(f"  {meth:>4} {k}: {v['value']:.3f} +- {v['err']:.3f}")
    with open(os.path.join(HERE, "fig_sun_demo_caption.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(cap) + "\n")
    log(f"figure -> {pdf} (+ .png, + caption sidecar)")


# ------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["u1", "su2", "su3"])
    ap.add_argument("--stage", default="all", choices=["all"] + STAGE_ORDER)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--no_fig", action="store_true")
    ap.add_argument("--min_free_mib", type=int, default=6000)
    ap.add_argument("--max_vram_mib", type=int, default=2500)
    for k in ("L", "n_step", "batch", "eras", "epochs", "eval_n_meas",
              "ti_meas", "ti_therm", "pre_meas", "n_boot"):
        ap.add_argument("--" + k, type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--var_reg", type=float, default=None)
    args = ap.parse_args()

    over = {k: getattr(args, k) for k in
            ("L", "n_step", "batch", "eras", "epochs", "eval_n_meas", "ti_meas",
             "ti_therm", "pre_meas", "n_boot", "lr", "var_reg")}

    if args.merge:
        merge_and_figure(make_fig=not args.no_fig)
        return
    if not args.group:
        raise SystemExit("need --group or --merge")
    if args.smoke:
        global _SFX
        _SFX = "_smoke"
    if args.bench:
        P = dict(PROTOCOL)
        P.update({k: v for k, v in over.items() if v is not None})
        bench(args.group, args.device, P)
        return
    try:
        run_group(args.group, args.stage, args.device, args.smoke,
                  args.min_free_mib, args.max_vram_mib, over)
    except Exception:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
