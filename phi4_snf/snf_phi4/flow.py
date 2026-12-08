"""SNF flow for phi^4.  Mirrors xy_snf/snf_xy/flow.py but with kappa as the
coupling to anneal (instead of beta).
"""
import torch
import torch.nn as nn

from .smearing import Phi4Smearing


class NEDPhi4(nn.Module):
    """Stochastic non-equilibrium MCMC layer for phi^4.

    update(phi, kappa, device=None) is a kappa-dependent kernel (e.g. HMC) that
    leaves exp(-S(.,kappa)) invariant; pseudo-heat Q = S(phi_new, kappa)
    - S(phi_old, kappa).
    """
    def __init__(self, action, kappa, update, device, nupdates=1):
        super().__init__()
        self.action = action
        self.kappa = float(kappa)
        self.update = update
        self.device = device
        self.nupdates = nupdates

    def forward(self, phi):
        # NOTE: detach BEFORE running the MC kernel.  HMC has Metropolis
        # accept/reject and Wolff-cluster has stochastic bond decisions, both
        # of which break autograd or produce huge gradients (we measured
        # gradient norms ~1e+45 if we backprop through them).  The standard
        # SNF recipe is to treat the stochastic kernel as a sampler: gradient
        # flows through smearing log-Jacobians and re-evaluations of the
        # action only.  See xy_snf/snf_xy/montecarlo.py NED_update for the
        # same fix.
        s_old = self.action(phi, self.kappa)
        phi_d = phi.detach()
        with torch.no_grad():
            for _ in range(self.nupdates):
                phi_d = self.update(phi_d, self.kappa, device=self.device)
        s_new = self.action(phi_d, self.kappa)
        Q = s_new - s_old
        dlogJ = torch.zeros(phi.shape[0], dtype=phi.dtype, device=phi.device)
        return phi_d, Q, dlogJ


class FlowPhi4(nn.Module):
    def __init__(self, action, couplings, layers):
        super().__init__()
        self.action = action
        self.layers = layers
        self.couplings = couplings

    def forward(self, phi, s0):
        B = phi.shape[0]
        Q = torch.zeros(B, dtype=phi.dtype, device=phi.device)
        logJ = torch.zeros(B, dtype=phi.dtype, device=phi.device)
        for layer in self.layers:
            phi, dQ, dlogJ = layer.forward(phi)
            if isinstance(dQ, torch.Tensor):
                Q = Q + dQ
            logJ = logJ + dlogJ
        return phi, Q, logJ

    def __call__(self, phi, s0):
        phi, Q, logJ = self.forward(phi, s0)
        st = self.action(phi, self.couplings[-1])
        w = st - s0 - Q - logJ
        return phi, w, st, Q, logJ

    def forward_obs(self, phi, s0, int_meas=8):
        """Instrumented forward returning the cumulative work W (and Q, logJ,
        action, coupling) at `int_meas` points along the anneal. Used only for
        weight-evolution diagnostics; does NOT change forward()/__call__ so
        existing callers are unaffected. Returns (phi, Q, logJ, int_obs) with
        int_obs of shape (B, int_meas, 5) = [W_cum, Q_cum, logJ_cum, S, kappa]."""
        B = phi.shape[0]
        Q = torch.zeros(B, dtype=phi.dtype, device=phi.device)
        logJ = torch.zeros(B, dtype=phi.dtype, device=phi.device)
        int_obs = torch.zeros((B, int_meas, 5), dtype=phi.dtype, device=phi.device)
        l = 0
        m = 0
        n_couplings = len(self.couplings)
        for layer in self.layers:
            phi, dQ, dlogJ = layer.forward(phi)
            if isinstance(dQ, torch.Tensor):
                Q = Q + dQ
            logJ = logJ + dlogJ
            if isinstance(layer, NEDPhi4):
                if (l + 1) % max(1, (n_couplings // int_meas)) == 0 and m < int_meas:
                    st = self.action(phi, self.couplings[l])
                    int_obs[:, m, 0] = st - s0 - Q - logJ
                    int_obs[:, m, 1] = Q
                    int_obs[:, m, 2] = logJ
                    int_obs[:, m, 3] = st
                    int_obs[:, m, 4] = float(self.couplings[l])
                    m += 1
                l += 1
        return phi, Q, logJ, int_obs

    def compute_metrics(self, w):
        wd = w.detach()
        wdm = wd.mean()
        expwm = torch.mean(torch.exp(-(wd - wdm)))
        DF = -torch.log(expwm) + wdm
        ess = (expwm ** 2) / torch.mean(torch.exp(-2.0 * (wd - wdm)))
        return DF, ess


def make_NED_phi4(kappas, action, update, device, nupdates=1):
    layers = []
    for k in kappas:
        layers.append(NEDPhi4(action, k, update, device, nupdates=nupdates))
    return FlowPhi4(action, kappas, nn.ModuleList(layers).to(device))


def make_SNF_phi4(kappas, action, update, smearing_factory, device, nupdates=1):
    layers = []
    for k in kappas:
        layers.append(smearing_factory())
        layers.append(NEDPhi4(action, k, update, device, nupdates=nupdates))
    return FlowPhi4(action, kappas, nn.ModuleList(layers).to(device))
