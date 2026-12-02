"""Direct sanity check: what is <W> at init for SNF(rho_init=0.01) ns=64
vs NE-MCMC?  Investigate the huge <W>=-0.195 we saw, which seems wrong."""
import math, torch
from snf_xy.physics import XYAction
from snf_xy.mc_local import init_update_local, local_thermalize
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.smearing import XYStoutSmearing
from snf_xy import flow as fw

torch.set_default_dtype(torch.float32)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
L = 16
b0, bt = 0.85, 1.25
ns = 64
batch = 64

action = XYAction(2)
update = init_update_local(L, L, device, torch.float32, n_or=2)
masks = checkerboard_masks(L, L, device, torch.float32)
betas = torch.linspace(b0 + (bt - b0) / ns, bt, ns, device=device, dtype=torch.float32)

# Thermalize prior
pool = local_thermalize(batch, L, b0, 1.0, device, torch.float32,
                        n_therm=400, n_or=2)
s0 = action(pool, b0)

# NE-MCMC
flow_ne = fw.make_NED(betas, action, update, device)
x, w_ne, st, q_ne, lj_ne, _ = flow_ne(pool, s0)
print(f"NE-MCMC: <W>={w_ne.mean().item():.3f}  varW={w_ne.var().item():.3f}  "
      f"<Q>={q_ne.mean().item():.3f}  <logJ>={lj_ne.mean().item():.3f}")

# SNF rho_init=0.01
def sf01():
    return XYStoutSmearing(L, L, 2, device, torch.float32, smearing_steps=2,
                            rho_init=0.01)
flow_snf = fw.make_SNF(betas, action, update, sf01, device)
x, w_snf, st, q_snf, lj_snf, _ = flow_snf(pool, s0)
print(f"SNF(0.01): <W>={w_snf.mean().item():.3f}  varW={w_snf.var().item():.3f}  "
      f"<Q>={q_snf.mean().item():.3f}  <logJ>={lj_snf.mean().item():.3f}")

# SNF rho_init=0.0 (true identity)
def sf0():
    return XYStoutSmearing(L, L, 2, device, torch.float32, smearing_steps=2,
                            rho_init=0.0)
flow_snf0 = fw.make_SNF(betas, action, update, sf0, device)
x, w_snf0, st, q_snf0, lj_snf0, _ = flow_snf0(pool, s0)
print(f"SNF(0.0 = identity): <W>={w_snf0.mean().item():.3f}  varW={w_snf0.var().item():.3f}  "
      f"<Q>={q_snf0.mean().item():.3f}  <logJ>={lj_snf0.mean().item():.3f}")
rho_vals = [float(p) for p in sf0().print_parameters()]
print(f"  rho at init: {rho_vals}")

# Check that ns=32 NE-MCMC matches the prior wdist experiment (-132.5)
betas32 = torch.linspace(b0 + (bt - b0) / 32, bt, 32, device=device, dtype=torch.float32)
flow_ne32 = fw.make_NED(betas32, action, update, device)
x, w, _, _, _, _ = flow_ne32(pool, s0)
print(f"NE-MCMC ns=32: <W>={w.mean().item():.3f}")
