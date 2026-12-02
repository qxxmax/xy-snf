"""SU(2)-equivariant geodesic-staple transport layer on S^3 (2D principal
chiral model), generalizing the O(2)-equivariant "XY stout" layer of
snf_xy/smearing.py / smearing_o2.py.  Derivations: theory/transport_su2.tex.

Configuration layout (same as su2/pcm.py): real tensor u of shape
(B, L1, L2, 4), float64, |u_x| = 1, quaternion components of
U = u0*1 + i*(u1*sigma_x + u2*sigma_y + u3*sigma_z).  The global symmetry
U -> V U W^dag acts on u as SO(4) (O(4) with the improper U -> U^dag).

Map (one checkerboard substep; neighbours of active sites frozen):

    s_x     = sum_mu (u_{x+mu} + u_{x-mu})            staple 4-vector
    rho_x   = |s_x|,  omega_x = s_x / rho_x           SU(2) polar decomposition
    cos(theta_x) = u_x . omega_x,  theta_x in [0, pi]
    u'_x    = cos(g(theta_x)) omega_x
              + (sin g(theta_x) / sin theta_x) (u_x - cos theta_x omega_x)

with g(.; rho_x): [0,pi] -> [0,pi] strictly increasing, g(0)=0, g(pi)=pi.
The point moves along the geodesic towards/away from the staple direction;
equivariance is manifest because only dot products, norms and linear
combinations of (u_x, s_x) appear.

Log-Jacobian w.r.t. the round (Haar) measure, exactly diagonal over active
sites (staple frozen):

    log|det J| = sum_active [ log g'(theta_x) + 2 log( sin g / sin theta ) ]

(the d=1 case of the general S^d factor g'(theta)(sin g/sin theta)^{d-1}
reproduces the XY formula (1+R cos)/(1+2R cos+R^2) of snf_xy for the stout
profile below; see tests_transport_su2.py::test_d1_reduction).

Two profile families are provided:
  * RQSProfile   -- monotone rational-quadratic spline (Durkan et al.,
                    arXiv:1906.04032) on [0,pi]: monotone by construction,
                    endpoints exact, closed-form inverse, optionally
                    conditioned on the invariant rho_x with a smooth gate
                    h(rho)=rho^2/(rho^2+rho0^2) so that g -> id as rho -> 0.
  * StoutProfile -- closed-form family g_a(t) = atan2(sin t, cos t + a),
                    a = lambda*rho_x, lambda = 0.24*sigmoid(raw) < 1/4,
                    the exact S^3 analogue of the XY production layer
                    (u' propto u + lambda*s).

API mirrors snf_xy.smearing.XYStoutSmearing: forward(cfgs) and inverse(cfgs)
return (cfgs, 0.0, dlogJ), updating the even then odd sublattice (inverse in
reverse order), so the layer can be dropped into snf_xy.flow.Flow.

NOTE ON SHARED HELPERS / INTENDED MERGE: su2/pcm.py (written in parallel)
owns the configuration conventions and matrix converters; this module only
adds the quaternion Hamilton product below, which pcm.py currently lacks.
If quat_mul/quat_conj later move into pcm.py with the same signatures and
the scalar-first convention, delete the block below and import them instead.
With m(u) = to_matrix(u) of pcm.py one has m(a) @ m(b) = m(quat_mul(b, a)):
matrix multiplication is the OPPOSITE Hamilton product in this convention
(unit-tested in tests_transport_su2.py::test_polar_lemma_and_conventions).
"""

import math

import torch

# --------------------------------------------------------------------------- #
# quaternion helpers (self-contained block; see merge note in the docstring)
# --------------------------------------------------------------------------- #


def quat_mul(a, b):
    """Hamilton product of scalar-first quaternions, (..., 4) x (..., 4)."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def quat_conj(q):
    """Quaternion conjugate (u0, -vec u); in matrix language U -> U^dagger."""
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


# --------------------------------------------------------------------------- #
# staple, invariants, checkerboard
# --------------------------------------------------------------------------- #


def staple(u):
    """Nearest-neighbour staple 4-vector s_x = sum_mu (u_{x+mu} + u_{x-mu}).

    u: (..., L1, L2, 4); lattice dims are -3, -2.  Because sums of SU(2)
    matrices are real multiples of SU(2) matrices (quaternion algebra),
    s_x encodes Sigma_x = rho_x * Omega_x with rho_x = |s_x|.
    """
    s = torch.zeros_like(u)
    for dim in (-3, -2):
        s = s + torch.roll(u, 1, dims=dim) + torch.roll(u, -1, dims=dim)
    return s


def checkerboard_mask(L1, L2, parity, device):
    """Bool mask (L1, L2), True on sites with (x1 + x2) % 2 == parity."""
    rr, cc = torch.meshgrid(
        torch.arange(L1, device=device),
        torch.arange(L2, device=device),
        indexing="ij",
    )
    return (rr + cc) % 2 == parity


def polar_decompose_staple(u, tiny=1e-300):
    """rho = |s| and omega = s/rho (safe divide; omega = 0 where s = 0)."""
    s = staple(u)
    rho = s.norm(dim=-1)
    omega = s / rho.clamp_min(tiny).unsqueeze(-1)
    return rho, omega


def pole_angle(u, omega):
    """theta = atan2(|u_perp|, u.omega) in [0, pi], plus cos(theta), sin(theta)
    (= |u_perp|, exact at both poles) and the unnormalized tangent u_perp."""
    c = (u * omega).sum(-1)
    perp = u - c.unsqueeze(-1) * omega
    st = perp.norm(dim=-1)
    theta = torch.atan2(st, c)
    return theta, c, st, perp


# --------------------------------------------------------------------------- #
# monotone rational-quadratic spline on [0, pi]  (Durkan et al. 2019)
# --------------------------------------------------------------------------- #


def _rqs_knots(raw_w, raw_h, raw_d, min_frac=1e-2, dlog_max=2.0):
    """Raw (unconstrained) parameters -> knots and derivatives.

    raw_w, raw_h: (..., K); raw_d: (..., K+1).  Widths/heights are softmax
    with a minimal bin fraction (monotone by construction, endpoints 0 and pi
    EXACT by explicit concatenation); derivatives d = exp(dlog_max*tanh(raw))
    in [e^-dlog_max, e^dlog_max].  raw = 0 gives exactly the identity map.

    min_frac and dlog_max bound the condition number of the map: the
    round-trip error of forward+inverse scales like eps_mach / min g', so
    the defaults keep double-precision round trips at the 1e-13 level while
    leaving ample expressivity (slope ratios up to ~1e4 across [0, pi]).
    """
    K = raw_w.shape[-1]
    pi = math.pi

    def knots(raw):
        frac = torch.softmax(raw, dim=-1)
        frac = min_frac + (1.0 - K * min_frac) * frac
        cum = pi * torch.cumsum(frac, dim=-1)
        zero = torch.zeros_like(cum[..., :1])
        full = torch.full_like(cum[..., :1], pi)
        return torch.cat([zero, cum[..., :-1], full], dim=-1)  # (..., K+1)

    cw = knots(raw_w)
    ch = knots(raw_h)
    d = torch.exp(dlog_max * torch.tanh(raw_d))
    return cw, ch, d


def _gather(t, idx):
    return torch.gather(t, -1, idx.unsqueeze(-1)).squeeze(-1)


def _rqs_bin(x, knots):
    K = knots.shape[-1] - 1
    idx = torch.searchsorted(knots.contiguous(), x.unsqueeze(-1), right=True)
    return (idx.squeeze(-1) - 1).clamp_(0, K - 1)


def _rqs_terms(idx, cw, ch, d):
    x0 = _gather(cw, idx)
    w = _gather(cw, idx + 1) - x0
    y0 = _gather(ch, idx)
    h = _gather(ch, idx + 1) - y0
    s = h / w
    d0 = _gather(d, idx)
    d1 = _gather(d, idx + 1)
    q = d1 + d0 - 2.0 * s
    return x0, w, y0, h, s, d0, d1, q


def rqs_forward(theta, cw, ch, d):
    """g(theta), g'(theta) for the monotone RQ spline with the given knots.

    g' > 0 for any positive widths/heights/derivatives: the denominator
    s + q*xi*(1-xi) = s*(1-2*xi*(1-xi)) + (d0+d1)*xi*(1-xi) >= s/2 > 0.
    """
    idx = _rqs_bin(theta, cw)
    x0, w, y0, h, s, d0, d1, q = _rqs_terms(idx, cw, ch, d)
    xi = ((theta - x0) / w).clamp(0.0, 1.0)
    om = 1.0 - xi
    den = s + q * xi * om
    g = y0 + h * (s * xi * xi + d0 * xi * om) / den
    gp = s * s * (d1 * xi * xi + 2.0 * s * xi * om + d0 * om * om) / (den * den)
    return g, gp


def rqs_inverse(y, cw, ch, d):
    """theta = g^{-1}(y) (closed form: stable quadratic root per bin) and
    g'(theta) evaluated at the recovered theta.

    One Newton polish step follows the closed-form root: it only removes the
    O(eps_mach/g') floating-point rounding of the quadratic formula (the
    inverse is still analytic; nothing is iterated to convergence)."""
    idx = _rqs_bin(y, ch)
    x0, w, y0, h, s, d0, d1, q = _rqs_terms(idx, cw, ch, d)
    dy = y - y0
    a2 = h * (s - d0) + dy * q
    b2 = h * d0 - dy * q
    c2 = -s * dy
    disc = (b2 * b2 - 4.0 * a2 * c2).clamp_min(0.0)
    xi = (2.0 * c2) / (-b2 - torch.sqrt(disc))
    xi = xi.clamp(0.0, 1.0)

    om = 1.0 - xi
    den = s + q * xi * om
    g_val = y0 + h * (s * xi * xi + d0 * xi * om) / den
    gp = s * s * (d1 * xi * xi + 2.0 * s * xi * om + d0 * om * om) / (den * den)
    xi = (xi - (g_val - y) / (w * gp)).clamp(0.0, 1.0)

    om = 1.0 - xi
    theta = x0 + xi * w
    den = s + q * xi * om
    gp = s * s * (d1 * xi * xi + 2.0 * s * xi * om + d0 * om * om) / (den * den)
    return theta, gp


# --------------------------------------------------------------------------- #
# radial profiles g(theta; rho)
# --------------------------------------------------------------------------- #


class RQSProfile(torch.nn.Module):
    """Monotone RQ-spline profile, optionally conditioned on the invariant rho.

    condition_on_rho=True: raw spline parameters are produced by a tiny MLP of
    the invariant feature rho/(2*D_neighbours) and multiplied by the smooth
    gate h(rho) = rho^2/(rho^2 + rho0^2).  h(0) = 0 gives exactly the identity
    profile, so the layer extends continuously (identity) across the
    measure-zero set {s_x = 0} where omega_x is undefined.

    condition_on_rho=False: one global raw parameter vector (rho-independent
    profile); the {s_x = 0} set is then handled only by the rho_eps guard of
    the transport (identity forced on a measure-zero shell; see the theory
    note, "global parameters" convention).
    """

    def __init__(self, n_bins=8, condition_on_rho=True, hidden=16, rho0=0.5,
                 min_frac=1e-2, dlog_max=2.0, dtype=torch.float64):
        super().__init__()
        self.n_bins = n_bins
        self.condition_on_rho = condition_on_rho
        self.rho0 = rho0
        self.min_frac = min_frac
        self.dlog_max = dlog_max
        n_par = 3 * n_bins + 1
        if condition_on_rho:
            self.net = torch.nn.Sequential(
                torch.nn.Linear(1, hidden, dtype=dtype),
                torch.nn.Tanh(),
                torch.nn.Linear(hidden, n_par, dtype=dtype),
            )
        else:
            self.raw = torch.nn.Parameter(torch.zeros(n_par, dtype=dtype))

    def randomize_(self, scale=1.0, generator=None):
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(scale * torch.randn(p.shape, generator=generator,
                                            dtype=p.dtype))
        return self

    def _knots(self, rho):
        K = self.n_bins
        if self.condition_on_rho:
            feat = (rho / 4.0).unsqueeze(-1)
            gate = (rho * rho / (rho * rho + self.rho0 ** 2)).unsqueeze(-1)
            raw = self.net(feat) * gate
        else:
            raw = self.raw.expand(*rho.shape, 3 * K + 1)
        return _rqs_knots(raw[..., :K], raw[..., K:2 * K], raw[..., 2 * K:],
                          min_frac=self.min_frac, dlog_max=self.dlog_max)

    def g(self, theta, rho):
        cw, ch, d = self._knots(rho)
        return rqs_forward(theta, cw, ch, d)

    def g_inv(self, y, rho):
        cw, ch, d = self._knots(rho)
        return rqs_inverse(y, cw, ch, d)


class StoutProfile(torch.nn.Module):
    """Closed-form profile g_a(t) = atan2(sin t, cos t + a), a = lambda*rho.

    Exactly the S^3 "add the scaled staple and reproject" map
    u' = (u + lambda*s)/|u + lambda*s|, and, restricted to d=1, exactly the
    XY production layer of snf_xy (a <-> R_x): its derivative
    g' = (1 + a cos t)/(1 + 2 a cos t + a^2) is the XY Jacobian.
    lambda = lam_max*sigmoid(raw) with lam_max = 0.24 < 1/4 ensures
    a <= lam_max*rho_max = 0.96 < 1 (rho <= 2*D = 4), hence invertibility --
    the same bound as the XY code's rho_max = 0.24.
    """

    def __init__(self, lam_max=0.24, raw_init=0.0, dtype=torch.float64):
        super().__init__()
        self.lam_max = lam_max
        self.raw = torch.nn.Parameter(torch.tensor(raw_init, dtype=dtype))

    def randomize_(self, scale=1.0, generator=None):
        with torch.no_grad():
            self.raw.copy_(scale * torch.randn((), generator=generator,
                                               dtype=self.raw.dtype))
        return self

    def lam(self):
        return self.lam_max * torch.sigmoid(self.raw)

    def g(self, theta, rho):
        a = self.lam() * rho
        st, ct = torch.sin(theta), torch.cos(theta)
        g = torch.atan2(st, ct + a)
        gp = (1.0 + a * ct) / (1.0 + 2.0 * a * ct + a * a)
        return g, gp

    def g_inv(self, y, rho):
        # same algebra as snf_xy.smearing.XYStoutSmearing.inverse: with
        # r = |u + lambda*s| one has r = a cos y + sqrt(1 - a^2 sin^2 y) and
        # theta = atan2(r sin y, r cos y - a).
        a = self.lam() * rho
        sy, cy = torch.sin(y), torch.cos(y)
        r = a * cy + torch.sqrt((1.0 - (a * sy) ** 2).clamp_min(0.0))
        theta = torch.atan2(r * sy, r * cy - a)
        ct = torch.cos(theta)
        gp = (1.0 + a * ct) / (1.0 + 2.0 * a * ct + a * a)
        return theta, gp


# --------------------------------------------------------------------------- #
# the transport layer
# --------------------------------------------------------------------------- #


class GeodesicStapleTransportSU2(torch.nn.Module):
    """Checkerboard-masked geodesic transport along the staple direction.

    forward(cfgs) / inverse(cfgs) take (B, L1, L2, 4) unit 4-vectors and
    return (cfgs', 0.0, dlogJ) with dlogJ of shape (B,), mirroring the
    snf_xy.smearing API (the 0.0 is the heat placeholder).  forward updates
    parity 0 then parity 1; inverse undoes them in reverse order.

    pole_eps: where sin(theta) < pole_eps the transverse ratio
       sin g/sin theta (a 0/0 form at the poles) is replaced by its limit
       g'(theta).  The crossover 3e-6 ~ eps_mach^(1/3) balances the rounding
       noise of the direct quotient, O(eps_mach/sin theta), against the
       O(sin^2 theta) deviation of the limit form; on either branch the
       reported log-det agrees with the true Jacobian of the map as
       implemented to ~1e-10, and to ~1e-14 deep inside either regime, so
       forward and inverse log-dets cancel to that accuracy even at
       theta = 0, pi (verified in tests_transport_su2.py::test_stability).
    rho_eps: where rho < rho_eps the site is passed through unchanged with
       zero log-Jacobian (measure-zero staple-free set; with a gated
       RQSProfile the map is the identity there anyway, continuously).
    """

    def __init__(self, profile, pole_eps=3e-6, rho_eps=1e-12):
        super().__init__()
        self.profile = profile
        self.pole_eps = pole_eps
        self.rho_eps = rho_eps

    # -- one masked substep (staple of active sites is frozen) -------------- #
    def _substep(self, u, parity, inverse):
        B, L1, L2 = u.shape[0], u.shape[1], u.shape[2]
        mask = checkerboard_mask(L1, L2, parity, u.device)  # (L1, L2) bool
        rho, omega = polar_decompose_staple(u)
        theta_in, c_in, st_in, perp = pole_angle(u, omega)

        if not inverse:
            theta_out, gp = self.profile.g(theta_in, rho)
        else:
            theta_out, gp = self.profile.g_inv(theta_in, rho)
        # applied-map derivative d(theta_out)/d(theta_in):
        deriv = gp if not inverse else 1.0 / gp

        # transverse stretch sin(theta_out)/sin(theta_in) with exact pole limit
        st_safe = st_in.clamp_min(self.pole_eps)
        ratio = torch.where(st_in > self.pole_eps,
                            torch.sin(theta_out) / st_safe, deriv)

        u_new = torch.cos(theta_out).unsqueeze(-1) * omega \
            + ratio.unsqueeze(-1) * perp
        u_new = u_new / u_new.norm(dim=-1, keepdim=True).clamp_min(1e-300)

        logdet_site = torch.log(deriv) + 2.0 * torch.log(ratio)

        # rho ~ 0 guard: identity map, zero log-Jacobian
        degen = rho < self.rho_eps
        u_new = torch.where(degen.unsqueeze(-1), u, u_new)
        logdet_site = torch.where(degen, torch.zeros_like(logdet_site),
                                  logdet_site)

        # apply only on the active sublattice
        m4 = mask.view(1, L1, L2, 1)
        u_out = torch.where(m4, u_new, u)
        dlogJ = torch.where(mask.view(1, L1, L2), logdet_site,
                            torch.zeros_like(logdet_site)).sum(dim=(1, 2))
        return u_out, dlogJ

    def forward_substep(self, u, parity):
        return self._substep(u, parity, inverse=False)

    def inverse_substep(self, u, parity):
        return self._substep(u, parity, inverse=True)

    def forward(self, cfgs):
        dlogJ = torch.zeros(cfgs.shape[0], dtype=cfgs.dtype,
                            device=cfgs.device)
        for parity in (0, 1):
            cfgs, dl = self.forward_substep(cfgs, parity)
            dlogJ = dlogJ + dl
        return cfgs, 0.0, dlogJ

    def inverse(self, cfgs):
        """Exact inverse of forward(); returns the log-Jacobian of the
        inverse map (= -dlogJ of forward evaluated at the preimage)."""
        dlogJ = torch.zeros(cfgs.shape[0], dtype=cfgs.dtype,
                            device=cfgs.device)
        for parity in (1, 0):
            cfgs, dl = self.inverse_substep(cfgs, parity)
            dlogJ = dlogJ + dl
        return cfgs, 0.0, dlogJ

    # -- diagnostics for the tests ------------------------------------------ #
    def invariants(self, u):
        """(theta, rho, g(theta;rho), g'(theta;rho)) on every site."""
        rho, omega = polar_decompose_staple(u)
        theta, _, _, _ = pole_angle(u, omega)
        g, gp = self.profile.g(theta, rho)
        return theta, rho, g, gp
