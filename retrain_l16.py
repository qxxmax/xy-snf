#!/usr/bin/env python3
"""Retrain a good L=16 SNF at beta_tar=1.12, gap=0.10 (the existing L16 ckpt is
only gap=0.40, which gives ESS~0.001 at beta=1.12).  Saves with the naming that
precise_eta.py / diag_paired.py expect:
  ckpts_matrix_L16/snf_O2_L16_bt1.120_g0.100.pt
"""
import math, time
from types import SimpleNamespace
import torch

from snf_xy.physics import XYAction
from snf_xy.mc_local import init_update_local, local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks
from snf_xy import flow as fw
from diag_paired import train_snf

L = 16
beta_tar, gap = 1.12, 0.10
device = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype = torch.float32
torch.set_default_dtype(dtype)
torch.manual_seed(12345)

args = SimpleNamespace(N_era=25, N_epoch=6, base_lr=3e-3, batch=96,
                       smearing_steps=2, shells='NN1,NN4', rho_max=0.24, n_step=64)
action = XYAction(2)
b0 = beta_tar - gap
delta0 = min(math.pi, 2.0 / max(b0, 0.2))
masks = checkerboard_masks(L, L, device, dtype)
pool0 = local_thermalize(384, L, b0, 1.0, device, dtype, n_therm=max(800, 30 * L), n_or=2)
refresh = lambda pl, b: local_sweep(pl, b, 1.0, delta0, masks, n_or=1)
betas = torch.linspace(b0 + gap / args.n_step, beta_tar, args.n_step, device=device, dtype=dtype)
update = init_update_local(L, L, device, dtype, n_or=2)

t0 = time.time()
flow, tt = train_snf(action, betas, b0, update, refresh, pool0, L, device, dtype, args)
print(f"trained L16 bt{beta_tar} g{gap} in {tt:.0f}s", flush=True)

out = f'ckpts_matrix_L16/snf_O2_L16_bt{beta_tar:.3f}_g{gap:.3f}.pt'
torch.save({'flow_state': flow.state_dict(), 'method': 'O2', 'L': L,
            'beta0': b0, 'beta_tar': beta_tar, 'n_step': args.n_step,
            'smearing_steps': args.smearing_steps, 'shells': args.shells,
            'rho_max': args.rho_max}, out)
print('saved ->', out, flush=True)
