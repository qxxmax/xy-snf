"""Temp GPU smoke test of warm_start_from_production (device-mismatch bug
regression check).  Tiny footprint: one flow at L=32, forward batch 2."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import torch
import receptive_field_scaling as rfs
from snf_xy.vram_gate import wait_for_vram

wait_for_vram(min_free_mib=6000, poll_s=30)
torch.manual_seed(0)
for arch in ('sh4', 'pass4'):
    flow, action, check = rfs.warm_start_from_production(arch, 32, 'cuda')
    x = torch.rand(2, 32, 32, device='cuda') * 6.28318
    s0 = action(x, rfs.B0)
    xo, w, *_ = flow(x, s0)
    print(arch, 'dev-check OK', {k: v for k, v in check.items()
                                 if k != 'source_ckpt'},
          'W:', w.detach().cpu().numpy(),
          'peakMiB:', round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
          flush=True)
    del flow
    torch.cuda.empty_cache()
print('gpu smoke OK', flush=True)
