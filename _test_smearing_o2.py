"""Round-trip + Jacobian check for XYStoutSmearingO2."""
import math, torch
from snf_xy.smearing_o2 import XYStoutSmearingO2

torch.manual_seed(0)
torch.set_default_dtype(torch.float32)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

L = 16
sm = XYStoutSmearingO2(L, L, 2, device, torch.float32, smearing_steps=2,
                        shells=('NN1', 'NN4', 'NN5'),
                        rho_max_total=0.4, rho_init=0.05)
with torch.no_grad():
    sm.raw.fill_(2.0)  # near-saturated
    rho_vals = sm.print_parameters()
    print(f"shells={sm.shells}, rho_k_max={sm.rho_k_max}")
    print(f"rho values (first sublattice): {rho_vals[0]}")

def wrap(t):
    return (t + math.pi) % (2 * math.pi) - math.pi

theta = torch.rand(8, L, L, device=device) * 6.283
# Diagnostic: max |Z_x| at this rho
Zr, Zi = sm._accumulate_Z(theta, 0, 0)
R = torch.sqrt(Zr ** 2 + Zi ** 2)
print(f"max |Z_x| over batch (sublattice 0) = {R.max().item():.3f}")
print(f"  (rho_max_total = {sm.rho_max_total})")
theta1, _, logJf = sm.forward(theta.clone())
theta2, _, logJr = sm.inverse(theta1.clone())
err_w = wrap(theta2 - theta).abs().max().item()
logJ_sum = (logJf + logJr).abs().max().item()
print(f"forward then inverse (wrapped) max |dtheta| = {err_w:.2e}")
print(f"max |logJ_fwd + logJ_inv|                  = {logJ_sum:.2e}")

# inverse first, then forward
theta_b = wrap(torch.rand(8, L, L, device=device) * 6.283 - 3.14)
theta_b1, _, logJr2 = sm.inverse(theta_b.clone())
theta_b2, _, logJf2 = sm.forward(theta_b1.clone())
err2 = wrap(theta_b2 - theta_b).abs().max().item()
print(f"inverse then forward (wrapped) max |dtheta| = {err2:.2e}")
print(f"max |logJf2 + logJr2| = {(logJf2+logJr2).abs().max().item():.2e}")

# Equivariance test: theta -> theta + alpha should give theta' -> theta' + alpha
alpha = 0.7
theta_a = theta + alpha
theta_a_smear, _, lj_a = sm.forward(theta_a.clone())
theta_smear, _, lj = sm.forward(theta.clone())
diff = wrap(theta_a_smear - theta_smear - alpha).abs().max().item()
print(f"\nO(2) equivariance test: max |theta'(theta+alpha) - theta'(theta) - alpha| = {diff:.2e}")
print(f"  logJ unchanged: |lj_a - lj| = {(lj_a - lj).abs().max().item():.2e}")
