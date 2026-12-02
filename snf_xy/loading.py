"""Unified loader for trained SNF checkpoints.

Historically checkpoints were saved under two naming schemes
(``snf_O2_L{L}_...`` from early runs and ``snf_O2_{kernel}_L{L}_...`` from
later runs) and spread over several directories (``ckpts_matrix_L*``,
``ckpts_matrix_retrain_L*``, ...).  Every analysis script so far duplicated
the search / rebuild boilerplate; this module gives them a single entry
point:

    from snf_xy.loading import load_trained_flow
    flow, meta = load_trained_flow(L=64, beta_tar=1.12, gap=0.10,
                                   device='cuda', dtype=torch.float32)

Nothing here modifies or moves existing checkpoints.
"""
import glob
import os

import torch

from .physics import XYAction
from .mc_local import init_update_local
from .flow import make_SNF
from .smearing import XYStoutSmearing
from .smearing_o2 import XYStoutSmearingO2

#: directories searched, in priority order (format-with-L patterns)
DEFAULT_SEARCH_DIRS = (
    'ckpts_matrix_L{L}',
    'ckpts_matrix_retrain_L{L}',
    'ckpts_matrix_kscale_L{L}_wolff',
)

#: filename patterns tried inside each directory, in priority order
FILENAME_PATTERNS = (
    'snf_{method}_L{L}_bt{bt:.3f}_g{gap:.3f}.pt',           # early scheme
    'snf_{method}_local_L{L}_bt{bt:.3f}_g{gap:.3f}.pt',     # later scheme
    'snf_{method}_wolff_L{L}_bt{bt:.3f}_g{gap:.3f}.pt',
    'snf_{method}_heatbath_L{L}_bt{bt:.3f}_g{gap:.3f}.pt',
)


def find_checkpoint(L, beta_tar, gap, method='O2', root='.',
                    search_dirs=DEFAULT_SEARCH_DIRS):
    """Return the path of the first matching checkpoint, or None."""
    for d in search_dirs:
        dpath = os.path.join(root, d.format(L=L))
        if not os.path.isdir(dpath):
            continue
        for pat in FILENAME_PATTERNS:
            p = os.path.join(dpath, pat.format(method=method, L=L,
                                               bt=beta_tar, gap=gap))
            if os.path.exists(p):
                return p
    return None


def list_checkpoints(root='.', method='O2'):
    """Enumerate all (L, beta_tar, gap, path) tuples found on disk."""
    import re
    out = []
    for dpath in glob.glob(os.path.join(root, 'ckpts_matrix*')):
        for p in glob.glob(os.path.join(dpath, f'snf_{method}*_L*_bt*_g*.pt')):
            m = re.search(r'_L(\d+)_bt([\d.]+)_g([\d.]+)\.pt$', os.path.basename(p))
            if m:
                out.append((int(m.group(1)), float(m.group(2)),
                            float(m.group(3)), p))
    return sorted(out)


def build_flow_from_state(sd, device, dtype, n_step=None, n_or=2):
    """Rebuild a Flow module from a checkpoint dict saved by matrix_o2.py."""
    L = sd['L']
    ns = n_step if n_step is not None else sd.get('n_step', 64)
    b0 = sd['beta0']
    bt = sd['beta_tar']
    ms = sd['smearing_steps']
    rho_max = sd.get('rho_max', 0.24)
    method = sd.get('method', 'O2')
    action = XYAction(2)
    betas = torch.linspace(b0 + (bt - b0) / ns, bt, ns, device=device, dtype=dtype)
    update = init_update_local(L, L, device, dtype, n_or=n_or)
    if method == 'O2':
        shells = tuple(sd['shells'].split(','))

        def sf():
            return XYStoutSmearingO2(L, L, 2, device, dtype, smearing_steps=ms,
                                     shells=shells, rho_max_total=rho_max)
    else:
        def sf():
            return XYStoutSmearing(L, L, 2, device, dtype, smearing_steps=ms,
                                   rho_max=rho_max)
    flow = make_SNF(betas, action, update, sf, device)
    flow.load_state_dict(sd['flow_state'])
    flow.eval()
    return flow, action, betas


def load_trained_flow(L, beta_tar, gap, method='O2', device='cpu',
                      dtype=torch.float32, root='.', n_or=2):
    """One-call loader: locate checkpoint, rebuild flow, return (flow, meta).

    meta contains action, betas, beta0, and the checkpoint path.
    Raises FileNotFoundError with the searched locations if nothing matches.
    """
    path = find_checkpoint(L, beta_tar, gap, method=method, root=root)
    if path is None:
        searched = [d.format(L=L) for d in DEFAULT_SEARCH_DIRS]
        raise FileNotFoundError(
            f'no {method} checkpoint for L={L}, beta_tar={beta_tar}, '
            f'gap={gap}; searched {searched} under {os.path.abspath(root)}')
    sd = torch.load(path, map_location=device, weights_only=False)
    flow, action, betas = build_flow_from_state(sd, device, dtype, n_or=n_or)
    meta = {'path': path, 'action': action, 'betas': betas,
            'beta0': sd['beta0'], 'beta_tar': sd['beta_tar'],
            'n_step': sd.get('n_step', 64), 'state': sd}
    return flow, meta
