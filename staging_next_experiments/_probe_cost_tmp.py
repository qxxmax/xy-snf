"""Cost/VRAM probe for the receptive-field scaling experiment (temp file).

Times training steps (fwd+bwd+opt) and no-grad measurement batches for the
three architectures at each volume, under today's GPU contention, and records
torch.cuda.max_memory_allocated per block.  Goes smallest-to-largest with a
projection guard so the probe itself never exceeds the 3 GB allocation cap.
Writes _probe_cost_tmp.json next to this file.
"""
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

from snf_xy.physics import XYAction
from snf_xy.mc_local import local_thermalize, local_sweep, init_update_local
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.smearing_o2 import XYStoutSmearingO2
from snf_xy import flow as fw
from snf_xy.vram_gate import wait_for_vram

OUT = os.path.join(ROOT, 'staging_next_experiments', '_probe_cost_tmp.json')
CAP_MIB = 3072
GUARD_MIB = 2900

ARCHS = {
    'base':  dict(shells=('NN1', 'NN4'), smearing_steps=2),
    'sh4':   dict(shells=('NN1', 'NN4', 'NN5', 'NN6'), smearing_steps=2),
    'pass4': dict(shells=('NN1', 'NN4'), smearing_steps=4),
}


def build_flow(L, arch, device, dtype, n_step=64, rho_max=0.24):
    action = XYAction(2)
    b0, bt = 1.02, 1.12
    betas = torch.linspace(b0 + (bt - b0) / n_step, bt, n_step,
                           device=device, dtype=dtype)
    update = init_update_local(L, L, device, dtype, n_or=2)

    def sf():
        return XYStoutSmearingO2(L, L, 2, device, dtype,
                                 smearing_steps=arch['smearing_steps'],
                                 shells=arch['shells'], rho_max_total=rho_max)

    return fw.make_SNF(betas, action, update, sf, device), action, b0


def probe_L(L, device, dtype, results, mem_per_bl2):
    delta0 = min(math.pi, 2.0 / 1.02)
    masks = checkerboard_masks(L, L, device, dtype)
    t0 = time.time()
    pool = local_thermalize(384, L, 1.02, 1.0, device, dtype, n_therm=60, n_or=2)
    therm_probe_s = time.time() - t0

    def refresh(pl, b):
        return local_sweep(pl, b, 1.0, delta0, masks, n_or=1)

    row = {'L': L, 'therm60_s': therm_probe_s}
    for name, arch in ARCHS.items():
        # projection guard: worst case scales ~ B*L^2
        proj = mem_per_bl2.get(name)
        train_bs = 96
        if proj is not None and proj * 96 * L * L / 2 ** 20 > GUARD_MIB:
            train_bs = 24
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        flow, action, b0 = build_flow(L, arch, device, dtype)
        opt = torch.optim.Adam(flow.parameters(), lr=3e-3)
        ts = []
        for i in range(3):
            idx = torch.randint(0, pool.shape[0], (train_bs,), device=device)
            x = pool[idx]
            s0 = action(x, b0).detach()
            torch.cuda.synchronize()
            t0 = time.time()
            opt.zero_grad()
            xo, w, *_ = flow(x, s0)
            loss = w.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
            opt.step()
            torch.cuda.synchronize()
            ts.append(time.time() - t0)
        mem = torch.cuda.max_memory_allocated() / 2 ** 20
        row[name] = {'train_bs': train_bs, 'step_s': float(np.median(ts[1:])),
                     'steps_s_all': [round(t, 3) for t in ts],
                     'peak_mib': round(mem, 1)}
        mem_per_bl2[name] = max(mem_per_bl2.get(name, 0.0),
                                mem * 2 ** 20 / (train_bs * L * L))
        del flow, opt
        torch.cuda.empty_cache()

    # measurement probe: no-grad forward, batch 256, baseline arch
    torch.cuda.reset_peak_memory_stats()
    flow, action, b0 = build_flow(L, ARCHS['base'], device, dtype)
    with torch.no_grad():
        idx = torch.randint(0, pool.shape[0], (256,), device=device)
        x = pool[idx]
        s0 = action(x, b0)
        torch.cuda.synchronize()
        t0 = time.time()
        xo, w, *_ = flow(x, s0)
        torch.cuda.synchronize()
        row['meas256'] = {'fwd_s': time.time() - t0,
                          'peak_mib': round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)}
    del flow
    torch.cuda.empty_cache()
    row['rss_gb'] = round(psutil.Process().memory_info().rss / 2 ** 30, 2)
    results[str(L)] = row
    print(json.dumps(row), flush=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=1)


def main():
    print(f'torch {torch.__version__}  cuda_available={torch.cuda.is_available()}',
          flush=True)
    if not wait_for_vram(min_free_mib=6000, poll_s=60, timeout_s=3600):
        raise SystemExit('vram gate timeout')
    device, dtype = 'cuda', torch.float32
    torch.set_default_dtype(dtype)
    torch.manual_seed(0)
    print(f'gpu={torch.cuda.get_device_name(0)}', flush=True)
    results, mem_per_bl2 = {}, {}
    for L in (32, 48, 64, 96):
        probe_L(L, device, dtype, results, mem_per_bl2)
    print('done', flush=True)


if __name__ == '__main__':
    main()
