"""2D SU(2) principal chiral model (PCM) as the O(4) nonlinear sigma model.

Batched GPU representation: a batch of B independent configurations is stored
as a real tensor u of shape (B, L, L, 4), float64, with |u_x| = 1 on every
site (quaternion components of the SU(2) matrix).

ACTION NORMALIZATION (fixed for this whole module -- do not change silently):

    S[U] = -(beta/2) * sum_{x} sum_{mu in {1,2}} Re Tr( U_x^dagger U_{x+mu} )

with each directed link (x, x+mu) counted ONCE (2*V links on an L x L periodic
lattice).  Writing U = u0*1 + i*(u1*sigma_x + u2*sigma_y + u3*sigma_z) with
u = (u0,u1,u2,u3) a unit 4-vector, one has the identity (unit-tested to
machine precision in tests_su2.py):

    Re Tr( U_x^dagger U_y ) = 2 * (u_x . u_y)

so that

    S = -beta * sum_{x,mu} u_x . u_{x+mu}

i.e. exactly the O(4) nonlinear sigma model in the STANDARD normalization;
our beta == beta_O(4).

Convention map used for all literature comparisons:
  * Edwards, Ferreira, Goodman, Sokal, Nucl. Phys. B380 (1992) 621
    [hep-lat/9112002] ("EFGS"): beta_EFGS = beta_O(4) = 2*beta_SU(2), where
    beta_SU(2) multiplies -sum Re Tr(U^dag U') (their eq. 1.3).  Their
    chi = V^{-1}<M^2> and their second-moment xi are IDENTICAL to ours; their
    energy is E_EFGS = 2*G(x)|_{|x|=1} = 2*E_link, i.e. twice our E below.
  * arXiv:2308.14628 (FA-HMC for SU(2) PCM): their beta = beta_ours/2 and
    their internal energy e equals our E_link exactly.

Observables (per configuration; chain averaging is done by the drivers):
  E      = (1/(2V)) sum_{x,mu} Re Tr(U_x^dag U_{x+mu})/2  = mean over the 2V
           links of u_x . u_{x+mu}   (in [-1,1]; EFGS "E" = 2 * this)
  chi    = (1/V) < |sum_x u_x|^2 >                       (no beta prefactor)
  G(p)   = (1/V) < |sum_x u_x e^{i p.x}|^2 >  at |p| = 2*pi/L (2 directions)
  xi_2nd = sqrt( chi/G(p_min) - 1 ) / (2 sin(pi/L))
  wall correlator C(t) of the SU(2)-invariant field u (two-point function of
  (1/2) Re Tr(U_0^dag U_x) summed over transverse coordinate).
"""

import ctypes
import math
import os
import subprocess

import torch


# --------------------------------------------------------------------------- #
# configurations
# --------------------------------------------------------------------------- #
def random_config(B, L, device="cuda", dtype=torch.float64):
    u = torch.randn(B, L, L, 4, device=device, dtype=dtype)
    return u / u.norm(dim=-1, keepdim=True)


def cold_config(B, L, device="cuda", dtype=torch.float64):
    u = torch.zeros(B, L, L, 4, device=device, dtype=dtype)
    u[..., 0] = 1.0
    return u


def normalize_(u):
    u /= u.norm(dim=-1, keepdim=True)
    return u


def random_unit4(B, device, dtype):
    r = torch.randn(B, 4, device=device, dtype=dtype)
    return r / r.norm(dim=-1, keepdim=True)


# --------------------------------------------------------------------------- #
# action / energy
# --------------------------------------------------------------------------- #
def link_sum(u):
    """sum_{x,mu} u_x . u_{x+mu} per configuration -> (B,)."""
    s = (u * torch.roll(u, -1, dims=1)).sum(-1) + (u * torch.roll(u, -1, dims=2)).sum(-1)
    return s.sum(dim=(1, 2))


def action(u, beta):
    """S = -(beta/2) sum_{x,mu} ReTr(U_x^dag U_{x+mu}) = -beta sum_{x,mu} u.u' -> (B,)."""
    return -beta * link_sum(u)


def energy_density(u, beta=None):
    """E = (1/(2V)) sum_{x,mu} ReTr(U^dag U')/2 = mean link u.u' -> (B,).

    Independent of beta under this normalization; the argument is kept for
    API uniformity.  EFGS's tabulated E equals 2*this.
    """
    B, L1, L2 = u.shape[0], u.shape[1], u.shape[2]
    return link_sum(u) / (2.0 * L1 * L2)


# --------------------------------------------------------------------------- #
# quaternion <-> SU(2) matrix
# --------------------------------------------------------------------------- #
def to_matrix(u):
    """(..., 4) real -> (..., 2, 2) complex128: U = u0*1 + i u.sigma."""
    u0, u1, u2, u3 = u[..., 0], u[..., 1], u[..., 2], u[..., 3]
    row0 = torch.stack([torch.complex(u0, u3), torch.complex(u2, u1)], dim=-1)
    row1 = torch.stack([torch.complex(-u2, u1), torch.complex(u0, -u3)], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def from_matrix(U):
    """(..., 2, 2) complex -> (..., 4) real, inverse of to_matrix."""
    u0 = 0.5 * (U[..., 0, 0].real + U[..., 1, 1].real)
    u3 = 0.5 * (U[..., 0, 0].imag - U[..., 1, 1].imag)
    u2 = 0.5 * (U[..., 0, 1].real - U[..., 1, 0].real)
    u1 = 0.5 * (U[..., 0, 1].imag + U[..., 1, 0].imag)
    return torch.stack([u0, u1, u2, u3], dim=-1)


# --------------------------------------------------------------------------- #
# reflection (the Wolff involution)
# --------------------------------------------------------------------------- #
def reflect(u, r):
    """u -> u - 2 (u.r) r, r: (B,4) unit vectors.  In matrix language this is
    U -> -R U^dagger R with R = r0 + i r_vec.sigma (tested in tests_su2.py)."""
    eps = torch.einsum("bxyc,bc->bxy", u, r)
    return u - 2.0 * eps[..., None] * r[:, None, None, :]


# --------------------------------------------------------------------------- #
# observables
# --------------------------------------------------------------------------- #
def magnetization(u):
    return u.sum(dim=(1, 2))  # (B, 4)


def chi_samples(u):
    """(1/V) |sum_x u_x|^2 per configuration -> (B,)."""
    V = u.shape[1] * u.shape[2]
    M = magnetization(u)
    return (M * M).sum(-1) / V


def gmin_samples(u):
    """(1/V) |u~(p)|^2 at |p| = 2*pi/L, averaged over the two directions -> (B,)."""
    B, L = u.shape[0], u.shape[1]
    ang = torch.arange(L, device=u.device, dtype=u.dtype) * (2.0 * math.pi / L)
    c, s = torch.cos(ang), torch.sin(ang)
    re1 = torch.einsum("bxyc,x->bc", u, c)
    im1 = torch.einsum("bxyc,x->bc", u, s)
    re2 = torch.einsum("bxyc,y->bc", u, c)
    im2 = torch.einsum("bxyc,y->bc", u, s)
    V = L * L
    g1 = (re1 * re1 + im1 * im1).sum(-1) / V
    g2 = (re2 * re2 + im2 * im2).sum(-1) / V
    return 0.5 * (g1 + g2)


def xi_2nd(chi_mean, gmin_mean, L):
    """Second-moment correlation length from the two lowest momenta:
    xi = sqrt(chi/G(p_min) - 1) / (2 sin(pi/L)).  Same definition as EFGS eq. 3.14."""
    ratio = chi_mean / gmin_mean - 1.0
    return math.sqrt(max(ratio, 0.0)) / (2.0 * math.sin(math.pi / L))


def wall_correlator(u):
    """C(t) = (1/L) sum_s W(s).W(s+t), W(t) = (1/L) sum_perp u -> (B, L).

    Two-point function of the SU(2)-invariant operator: W(s).W(s') is built
    from u_x.u_y = (1/2) Re Tr(U_x^dag U_y).
    """
    W = u.mean(dim=2)  # (B, L, 4)
    Wf = torch.fft.fft(W, dim=1)
    C = torch.fft.ifft((Wf * Wf.conj()).sum(-1), dim=1).real / W.shape[1]
    return C


# --------------------------------------------------------------------------- #
# resource reporting helpers
# --------------------------------------------------------------------------- #
def peak_host_ram_mib():
    """Peak working set of this process in MiB (Windows), or None."""
    try:
        import ctypes.wintypes as wt

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wt.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC),
                                               wt.DWORD]
        psapi.GetProcessMemoryInfo.restype = wt.BOOL
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(),
                                          ctypes.byref(pmc), pmc.cb):
            return None
        return pmc.PeakWorkingSetSize / 2**20
    except Exception:
        return None


def own_vram_mib_nvidia_smi():
    """This process's VRAM usage in MiB according to nvidia-smi, or None."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        me = os.getpid()
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == me:
                return float(parts[1])
        return None
    except Exception:
        return None


def gpu_mem_report():
    if not torch.cuda.is_available():
        return {}
    return {
        "max_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "max_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "nvidia_smi_process_mib": own_vram_mib_nvidia_smi(),
    }
