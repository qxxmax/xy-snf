"""
Training and evaluation runners. Mirrors snf_su3/snf_code/runners.py.

train: minimize <W> (reverse-KL / Jarzynski dissipated work).
eval : draw samples, reweight with e^{-W} to estimate physical observables of
       the target distribution (unbiased), plus Delta F and ESS.
"""

import math
import time
import torch

from . import physics as P


def train(flow, prior, optimizer, scheduler, N_era, N_epoch, device,
          log_every=10, history_file=None):
    history = {'loss': [], 'ESS': [], 'dF': [], 'var_loss': []}
    t0 = time.time()

    x_save, _ = prior()
    x_save = x_save.detach()
    for era in range(N_era):
        for epoch in range(N_epoch):
            optimizer.zero_grad()
            x, s0 = prior(cfgs=x_save.to(device))
            x = x.detach()
            s0 = s0.detach()
            x_save = x.clone()

            x, w, _, q, logJ, _ = flow(x, s0)
            df, ess = flow.compute_metrics(w)

            loss = w.mean()
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step(loss.item())

            history['loss'].append(loss.item())
            history['ESS'].append(ess.item())
            history['dF'].append(df.item())
            history['var_loss'].append(w.var().item())

        if (era % log_every == 0) or (era == N_era - 1):
            msg = (f"[era {era:4d}/{N_era}] loss(<W>)={history['loss'][-1]:.4f}  "
                   f"varW={history['var_loss'][-1]:.4f}  "
                   f"ESS={history['ESS'][-1]:.4f}  dF={history['dF'][-1]:.4f}  "
                   f"lr={optimizer.param_groups[0]['lr']:.2e}  "
                   f"{time.time()-t0:.0f}s")
            print(msg)
            if history_file is not None:
                with open(history_file, 'a') as f:
                    f.write(msg + '\n')
    return history


def _observables_from_fields(x, beta, J):
    """Per-configuration raw quantities used to build all observables."""
    M = P.magnetization(x)
    E = P.internal_energy_total(x, J)
    return {
        'energy': P.energy_density(x, J),
        'mag': M,
        'hel': P.helicity_modulus(x, beta, J),
        'vortex': P.vortex_density(x),
        '_M': M,
        '_E': E,
    }


def _combine(raw, logw, beta, V, idx=None):
    """Compute observables (incl. chi, Cv) from raw per-config tensors with
    self-normalized IS weights. `idx` optionally selects a bootstrap resample."""
    if idx is not None:
        lw = logw[idx]
        sel = {k: v[idx] for k, v in raw.items()}
    else:
        lw = logw
        sel = raw
    lw = lw - lw.max()
    w = torch.exp(lw)
    w = w / w.sum()

    def wmean(v):
        return (w * v).sum()

    M = sel['_M']
    E = sel['_E']
    out = {
        'energy': wmean(sel['energy']).item(),
        'mag': wmean(sel['mag']).item(),
        'hel': wmean(sel['hel']).item(),
        'vortex': wmean(sel['vortex']).item(),
        'chi': (beta * V * (wmean(M * M) - wmean(M) ** 2)).item(),
        'cv': (beta ** 2 / V * (wmean(E * E) - wmean(E) ** 2)).item(),
    }
    return out


def train_pooled(flow, pool, action, beta0, optimizer, scheduler,
                 N_era, N_epoch, batch, J=1.0, refresh_every=4, device='cpu',
                 log_every=20, history_file=None, refresh_sweep=None):
    """Train minimizing <W>, sampling the prior from a pre-thermalized pool
    (refreshed every `refresh_every` steps). `refresh_sweep(pool, beta0, J)`
    defaults to a Wolff sweep; pass a local sweep for speed. Returns updated pool."""
    if refresh_sweep is None:
        from .wolff import wolff_sweep
        refresh_sweep = lambda pl, b, j: wolff_sweep(pl, b, j)
    history = {'loss': [], 'ESS': [], 'dF': [], 'var_loss': []}
    t0 = time.time()
    step = 0
    psize = pool.shape[0]
    for era in range(N_era):
        for epoch in range(N_epoch):
            if step % refresh_every == 0:
                with torch.no_grad():
                    pool = refresh_sweep(pool, beta0, J)
            idx = torch.randint(0, psize, (batch,), device=pool.device)
            x = pool[idx]
            s0 = action(x, beta0).detach()
            optimizer.zero_grad()
            xo, w, st, q, lj, _ = flow(x, s0)
            df, ess = flow.compute_metrics(w)
            loss = w.mean()
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step(loss.item())
            history['loss'].append(loss.item())
            history['ESS'].append(ess.item())
            history['dF'].append(df.item())
            history['var_loss'].append(w.var().item())
            step += 1
        if (era % log_every == 0) or (era == N_era - 1):
            msg = (f"[era {era:4d}/{N_era}] <W>={history['loss'][-1]:.3f} "
                   f"varW={history['var_loss'][-1]:.3f} ESS={history['ESS'][-1]:.4f} "
                   f"lr={optimizer.param_groups[0]['lr']:.2e} {time.time()-t0:.0f}s")
            print(msg)
            if history_file:
                with open(history_file, 'a') as f:
                    f.write(msg + '\n')
    return history, pool


@torch.no_grad()
def evaluate(flow, prior, nmeas, beta_target, J=1.0, device='cpu', n_boot=200):
    works = []
    raw = {'energy': [], 'mag': [], 'hel': [], 'vortex': [], '_M': [], '_E': []}

    x0, s0 = prior()
    V = x0.shape[1] * x0.shape[2]
    for _ in range(nmeas):
        x0, s0 = prior(cfgs=x0)
        x, w, st, q, logJ, _ = flow(x0, s0)
        works.append(w.detach())
        d = _observables_from_fields(x, beta_target, J)
        for k in raw:
            raw[k].append(d[k].detach())

    W = torch.cat(works)
    raw = {k: torch.cat(v) for k, v in raw.items()}
    N = W.numel()
    logw = -W

    w_is = torch.exp(logw - logw.max())
    ess = (w_is.sum() ** 2) / (w_is ** 2).sum()
    dF = (-torch.logsumexp(-W, dim=0) + math.log(N)).item()

    central = _combine(raw, logw, beta_target, V)

    # Weighted bootstrap error bars.
    boot = {k: [] for k in central}
    for _ in range(n_boot):
        idx = torch.randint(0, N, (N,), device=W.device)
        b = _combine(raw, logw, beta_target, V, idx=idx)
        for k in b:
            boot[k].append(b[k])
    errs = {k: float(torch.tensor(boot[k]).std()) for k in boot}

    results = {'dF': dF, 'ESS': ess.item(), 'ESS_frac': (ess / N).item(),
               'N': N, 'work_mean': W.mean().item(), 'work_var': W.var().item()}
    for k in central:
        results[k] = central[k]
        results[k + '_err'] = errs[k]
    return results


@torch.no_grad()
def evaluate_pooled(flow, pool, action, beta0, beta_tar, nmeas, batch, J=1.0,
                    refresh_every=4, n_boot=150):
    """Reweighted observables + ESS, sampling prior from a Wolff pool."""
    from .wolff import wolff_sweep
    V = pool.shape[1] * pool.shape[2]
    works, raw = [], {k: [] for k in ['energy', 'mag', 'hel', 'vortex', '_M', '_E']}
    for i in range(nmeas):
        if i % refresh_every == 0:
            pool = wolff_sweep(pool, beta0, J)
        idx = torch.randint(0, pool.shape[0], (batch,), device=pool.device)
        x = pool[idx]
        s0 = action(x, beta0)
        xo, w, st, q, lj, _ = flow(x, s0)
        works.append(w)
        d = _observables_from_fields(xo, beta_tar, J)
        for k in raw:
            raw[k].append(d[k])
    W = torch.cat(works)
    raw = {k: torch.cat(v) for k, v in raw.items()}
    N = W.numel()
    logw = -W
    w_is = torch.exp(logw - logw.max())
    ess = ((w_is.sum() ** 2) / (w_is ** 2).sum()).item()
    central = _combine(raw, logw, beta_tar, V)
    boot = {k: [] for k in central}
    for _ in range(n_boot):
        bidx = torch.randint(0, N, (N,), device=W.device)
        b = _combine(raw, logw, beta_tar, V, idx=bidx)
        for k in b:
            boot[k].append(b[k])
    errs = {k: float(torch.tensor(boot[k]).std()) for k in boot}
    return {'ESS': ess, 'ESS_frac': ess / N, 'work_var': W.var().item(),
            **central, **{k + '_err': errs[k] for k in central}}, pool


@torch.no_grad()
def wolff_reference(L, beta, J, device, dtype, pool=4096, n_therm=None,
                    n_meas=50, n_skip=2, n_boot=200):
    """Direct Wolff measurement of all observables at `beta` (no reweighting).

    n_therm defaults to an L-aware value: equilibrating a cold quench to the
    ordered/critical regime needs ~O(10*L) Wolff sweeps; too few sweeps leaves
    the pool bimodal and corrupts fluctuation observables (Cv, chi).
    """
    from .wolff import wolff_sweep, wolff_thermalize
    if n_therm is None:
        n_therm = max(400, 12 * L)
    theta = wolff_thermalize(pool, L, beta, J, device, dtype, n_therm=n_therm)
    V = L * L
    raw = {'energy': [], 'mag': [], 'hel': [], 'vortex': [], '_M': [], '_E': []}
    for _ in range(n_meas):
        for _ in range(n_skip):
            theta = wolff_sweep(theta, beta, J)
        d = _observables_from_fields(theta, beta, J)
        for k in raw:
            raw[k].append(d[k])
    raw = {k: torch.cat(v) for k, v in raw.items()}
    N = raw['_M'].numel()
    logw = torch.zeros(N, device=device, dtype=dtype)  # uniform weights
    central = _combine(raw, logw, beta, V)
    boot = {k: [] for k in central}
    for _ in range(n_boot):
        idx = torch.randint(0, N, (N,), device=device)
        b = _combine(raw, logw, beta, V, idx=idx)
        for k in b:
            boot[k].append(b[k])
    errs = {k: float(torch.tensor(boot[k]).std()) for k in boot}
    out = {}
    for k in central:
        out[k] = central[k]
        out[k + '_err'] = errs[k]
    return out
