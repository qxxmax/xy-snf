"""Temp CPU smoke test: warm_start_from_production shapes, rho equality
against the real production ckpt, and a tiny forward pass."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import torch
import receptive_field_scaling as rfs

torch.manual_seed(0)
for arch in ('sh4', 'pass4'):
    flow, action, check = rfs.warm_start_from_production(arch, 32, 'cpu')
    print(arch, {k: v for k, v in check.items() if k != 'source_ckpt'})
    # compare rho_per_shell of layer 0 vs production
    from snf_xy.loading import build_flow_from_state
    sd = torch.load(check['source_ckpt'], map_location='cpu',
                    weights_only=False)
    pflow, _, _ = build_flow_from_state(sd, 'cpu', torch.float32, n_or=2)
    smear_new = [l for l in flow.layers if hasattr(l, 'rho_per_shell')][0]
    smear_old = [l for l in pflow.layers if hasattr(l, 'rho_per_shell')][0]
    for smi in range(2):
        for eo in range(2):
            rn = smear_new.rho_per_shell(smi, eo).detach()
            ro = smear_old.rho_per_shell(smi, eo).detach()
            d = float((rn[:2] - ro).abs().max())
            assert d < 1e-7, (arch, smi, eo, d)
    print(f'  layer-0 rho match OK; new-part rho:',
          smear_new.rho_per_shell(smear_new.smearing_steps - 1, 0)
          .detach().numpy())
    # tiny forward
    x = torch.rand(2, 32, 32) * 6.28318
    s0 = action(x, rfs.B0)
    xo, w, *_ = flow(x, s0)
    print(f'  forward OK: W = {w.detach().numpy()}')
print('smoke OK')
