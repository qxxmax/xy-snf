"""Round-trip test for XYStoutSmearing.inverse: forward(theta) then
inverse() must return theta (up to numerical tolerance), and the logJs
must be negatives of each other."""
import torch
from snf_xy.smearing import XYStoutSmearing

torch.manual_seed(0)
torch.set_default_dtype(torch.float32)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

L = 12
sm = XYStoutSmearing(L, L, 2, device, torch.float32, smearing_steps=2,
                      rho_init=0.05)
# bump rho up to something stronger for a harder test
with torch.no_grad():
    sm.raw.fill_(2.0)  # gives rho ~ rho_max * sigmoid(2) ~ 0.21
    print(f"rho values: {sm.print_parameters()}")

import math
def wrap(t):
    return (t + math.pi) % (2 * math.pi) - math.pi

theta = torch.rand(8, L, L, device=device) * 6.283
theta1, _, logJf = sm.forward(theta.clone())
theta2, _, logJr = sm.inverse(theta1.clone())
err_raw = (theta2 - theta).abs().max().item()
err_wrap = wrap(theta2 - theta).abs().max().item()
logJ_sum = (logJf + logJr).abs().max().item()
print(f"forward then inverse max |dtheta| raw = {err_raw:.2e}, wrapped = {err_wrap:.2e}")
print(f"max |logJ_fwd + logJ_inv|             = {logJ_sum:.2e}")
print(f"PASS (wrapped)" if err_wrap < 1e-3 and logJ_sum < 1e-3 else "FAIL")
# Try inverse then forward direction
theta_b = wrap(torch.rand(8, L, L, device=device) * 6.283 - 3.14)
theta_b1, _, logJr2 = sm.inverse(theta_b.clone())
theta_b2, _, logJf2 = sm.forward(theta_b1.clone())
err2 = wrap(theta_b2 - theta_b).abs().max().item()
print(f"inverse then forward (wrapped) max |dtheta| = {err2:.2e}")
print(f"max |logJf2 + logJr2| = {(logJf2+logJr2).abs().max().item():.2e}")
