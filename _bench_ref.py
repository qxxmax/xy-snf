import time, torch
torch.set_default_dtype(torch.float64)
from snf_xy.mc_local import local_reference
from snf_xy import runners

beta = 1.1
for L in [32, 64]:
    t0 = time.time(); rL = local_reference(L, beta, 1.0, 'cuda', torch.float64, pool=2048); tL = time.time() - t0
    print(f"L={L} LOCAL ({tL:.0f}s): E={rL['energy']:.4f} |m|={rL['mag']:.4f} chi={rL['chi']:.3f} cv={rL['cv']:.3f} vort={rL['vortex']:.4f}")
    t0 = time.time(); rW = runners.wolff_reference(L, beta, 1.0, 'cuda', torch.float64, pool=2048); tW = time.time() - t0
    print(f"L={L} WOLFF ({tW:.0f}s): E={rW['energy']:.4f} |m|={rW['mag']:.4f} chi={rW['chi']:.3f} cv={rW['cv']:.3f} vort={rW['vortex']:.4f}")
