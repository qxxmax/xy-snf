import torch, math, time
from snf_xy.wolff import wolff_thermalize, wolff_sweep
from snf_xy.physics import magnetization, energy_density, vortex_density

device, dtype = 'cuda', torch.float32
torch.set_default_dtype(dtype)

for L in [64, 128]:
    for beta in [1.25]:
        for nth in [500, 2000, 5000]:
            t0 = time.time()
            th = wolff_thermalize(64, L, beta, 1.0, device, dtype, n_therm=nth)
            m = magnetization(th).mean().item()
            e = energy_density(th).mean().item()
            v = vortex_density(th).mean().item()
            print(f'L={L:3d} beta={beta} n_therm={nth:5d}: '
                  f'|m|={m:.4f} E/V={e:.4f} vortex={v:.4f} '
                  f'({time.time()-t0:.0f}s)', flush=True)
