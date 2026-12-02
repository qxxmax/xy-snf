"""
SNF flow container for the XY model. Mirrors snf_su3/snf_code/flow.py.

A flow is a sequence of layers alternating deterministic smearing layers
(XYStoutSmearing, with log-Jacobian logJ) and stochastic NE-MCMC layers
(NED_update, with pseudo-heat Q). The generalized work of an evolution is

    W = S_target(x) - S_0(x_0) - Q - logJ

Note: unlike the SU(3) code (w = st - s0 - Q - 2*logJ), there is NO factor 2
here. The factor 2 in the gauge code comes from the real-coordinate Jacobian of
complex link matrices (|det|^2); XY angles are real 1D variables, so logJ enters
with coefficient 1.
"""

import torch

from .montecarlo import NED_update


class Flow(torch.nn.Module):
    def __init__(self, action, couplings, layers):
        super().__init__()
        self.action = action
        self.layers = layers
        self.couplings = couplings  # intermediate betas, last is target

    def forward(self, x, s0, int_meas=1):
        batch_size = x.shape[0]
        Q = torch.zeros(batch_size, dtype=x.dtype, device=x.device)
        logJ = torch.zeros(batch_size, dtype=x.dtype, device=x.device)
        int_obs = torch.zeros((batch_size, int_meas, 5), dtype=x.dtype, device=x.device)

        l = 0
        m = 0
        n_couplings = len(self.couplings)
        for layer in self.layers:
            x, dQ, dlogJ = layer.forward(x)
            Q = Q + dQ
            logJ = logJ + dlogJ
            if isinstance(layer, NED_update):
                if (l + 1) % max(1, (n_couplings // int_meas)) == 0 and m < int_meas:
                    st = self.action(x, self.couplings[l])
                    int_obs[:, m, 0] = st - s0 - Q - logJ      # work
                    int_obs[:, m, 1] = Q                       # heat
                    int_obs[:, m, 2] = logJ                    # jacobian
                    int_obs[:, m, 3] = st                      # action
                    int_obs[:, m, 4] = self.couplings[l]       # coupling
                    m += 1
                l += 1
        return x, Q, logJ, int_obs

    def __call__(self, x, s0, int_meas=1):
        x, Q, logJ, int_obs = self.forward(x, s0, int_meas=int_meas)
        st = self.action(x, self.couplings[-1])
        w = st - s0 - Q - logJ
        return x, w, st, Q, logJ, int_obs

    def compute_metrics(self, w):
        wd = w.detach()
        wdm = wd.mean()
        expwm = torch.mean(torch.exp(-(wd - wdm)))
        DF = -torch.log(expwm) + wdm
        ess = (expwm ** 2) / torch.mean(torch.exp(-2.0 * (wd - wdm)))
        return DF, ess

    def sample_(self, x, s0):
        with torch.no_grad():
            return self(x, s0)


def make_NED(betas, action, update, device, nupdates=1):
    layers = []
    for b in betas:
        layers.append(NED_update(action, b, update, device, nupdates=nupdates))
    return Flow(action, betas, torch.nn.ModuleList(layers).to(device))


def make_SNF(betas, action, update, smearing_factory, device, nupdates=1):
    """smearing_factory() -> a fresh XYStoutSmearing module (one per block)."""
    layers = []
    for b in betas:
        layers.append(smearing_factory())
        layers.append(NED_update(action, b, update, device, nupdates=nupdates))
    return Flow(action, betas, torch.nn.ModuleList(layers).to(device))
