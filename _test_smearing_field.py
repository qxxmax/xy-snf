"""Round-trip + Jacobian + equivariance check for XYStoutSmearingO2Field."""
import math, torch
from snf_xy.smearing_o2_field import XYStoutSmearingO2Field

torch.manual_seed(0)
torch.set_default_dtype(torch.float32)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

L = 16
sm = XYStoutSmearingO2Field(L, L, 2, device, torch.float32, smearing_steps=2,
                              shells=('NN1', 'NN4'), rho_max_total=0.24,
                              hidden=8, rho_init=0.05)
print(f"shells={sm.shells}, rho_k_max={sm.rho_k_max}, hidden={sm.hidden}")
print(f"rho values at R_norm=0.5 (first sublattice): {sm.print_parameters()[0]}")

def wrap(t):
    return (t + math.pi) % (2 * math.pi) - math.pi

theta = torch.rand(8, L, L, device=device) * 6.283
# Diagnostic: max |Z_x|
Zr, Zi = sm._accumulate_Z(theta, 0, 0)
R = torch.sqrt(Zr ** 2 + Zi ** 2)
print(f"max |Z_x| (sub 0) = {R.max().item():.3f} (rho_max_total={sm.rho_max_total})")

theta1, _, logJf = sm.forward(theta.clone())
theta2, _, logJr = sm.inverse(theta1.clone())
err_w = wrap(theta2 - theta).abs().max().item()
logJ_sum = (logJf + logJr).abs().max().item()
print(f"forward-inverse (wrapped) max |dtheta| = {err_w:.2e}")
print(f"max |logJf + logJr|                    = {logJ_sum:.2e}")

# Equivariance test
alpha = 0.7
theta_a = theta + alpha
theta_a_smear, _, lj_a = sm.forward(theta_a.clone())
theta_smear, _, lj = sm.forward(theta.clone())
diff = wrap(theta_a_smear - theta_smear - alpha).abs().max().item()
print(f"O(2) equivariance: max |theta'(theta+alpha) - theta'(theta) - alpha| = {diff:.2e}")
print(f"  logJ unchanged: |lj_a - lj| = {(lj_a - lj).abs().max().item():.2e}")

# Train-step smoke test: forward + backward
theta_in = torch.rand(4, L, L, device=device, requires_grad=False) * 6.283
theta_out, _, lj = sm.forward(theta_in.clone())
loss = (theta_out ** 2).sum() + lj.sum()
loss.backward()
g_norm = sum(p.grad.norm() ** 2 for p in sm.parameters()) ** 0.5
print(f"backward grad norm: {g_norm:.3e}")
