"""Shared utilities for the sector/weight-tail analysis (theory/sector_tail.tex).

Pure numpy; no torch import here so the stored-data scan runs CPU-only while
the GPU carries other jobs.  All angle conventions match snf_xy/physics.py:

  wrap(a)            -> representative in [-pi, pi)
  dx[b,r,c]          = wrap(theta[b,r,c+1] - theta[b,r,c])   (x = axis 2)
  dy[b,r,c]          = wrap(theta[b,r+1,c] - theta[b,r,c])   (y = axis 1)
  plaquette charge   q[b,r,c] = round((dx[r,c] + dy[r,c+1]
                                       - dx[r+1,c] - dy[r,c]) / 2pi)
  row winding        Wx[b,r] = round(sum_c dx[b,r,c] / 2pi)
  column winding     Wy[b,c] = round(sum_r dy[b,r,c] / 2pi)

Identities used as runtime checks:
  sum_{r,c} q = 0  (torus)         sum_c q[r,c] = Wx[r] - Wx[r+1]  (Stokes)
"""
import math
import zipfile

import numpy as np

TWO_PI = 2.0 * math.pi

# margin grid (radians): distance of a link difference to the wrapping
# boundary +-pi.  0.242316 = arcsin(0.24) is the certified single-substep
# bound delta_max; 0.484631 / 0.969263 are the 2*delta and 4*delta margins.
EPS_GRID = np.array([0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15,
                     0.242316, 0.484631, 0.969263], dtype=np.float64)


def wrap(a):
    """Wrap to [-pi, pi) (same arithmetic as snf_xy.physics.wrap_angle)."""
    return (a + math.pi) % TWO_PI - math.pi


def link_diffs(th):
    """th: (B, L, L) float array -> wrapped dx, dy."""
    dx = wrap(np.roll(th, -1, axis=2) - th)
    dy = wrap(np.roll(th, -1, axis=1) - th)
    return dx, dy


def plaq_charge(dx, dy):
    """Integer plaquette vorticity q in {-1, 0, +1}, shape (B, L, L)."""
    plaq = dx + np.roll(dy, -1, axis=2) - np.roll(dx, -1, axis=1) - dy
    return np.rint(plaq / TWO_PI).astype(np.int8)


def winding_rows(dx, dy):
    """Per-row / per-column winding integers and max deviation from integer."""
    sx = dx.sum(axis=2) / TWO_PI            # (B, L) rows
    sy = dy.sum(axis=1) / TWO_PI            # (B, L) cols
    wx = np.rint(sx)
    wy = np.rint(sy)
    dev = max(float(np.abs(sx - wx).max(initial=0.0)),
              float(np.abs(sy - wy).max(initial=0.0)))
    return wx.astype(np.int16), wy.astype(np.int16), dev


def sector_stats(th, eps_grid=EPS_GRID):
    """Full per-configuration sector/margin summary for a block of configs.

    Returns a dict of 1D arrays (length B) plus 'margin_counts' (B, n_eps).
    """
    th = np.ascontiguousarray(th, dtype=np.float32)
    B = th.shape[0]
    dx, dy = link_diffs(th)
    q = plaq_charge(dx, dy)
    q_abs = np.abs(q).sum(axis=(1, 2)).astype(np.int32)
    q_net = q.sum(axis=(1, 2), dtype=np.int32)

    wx, wy, int_dev = winding_rows(dx, dy)
    wx_med = np.rint(np.median(wx, axis=1)).astype(np.int16)
    wy_med = np.rint(np.median(wy, axis=1)).astype(np.int16)
    wx_mean = wx.mean(axis=1, dtype=np.float64)
    wy_mean = wy.mean(axis=1, dtype=np.float64)
    ndis_x = (wx != wx_med[:, None]).sum(axis=1).astype(np.int16)
    ndis_y = (wy != wy_med[:, None]).sum(axis=1).astype(np.int16)
    wmax_row = np.maximum(np.abs(wx).max(axis=1),
                          np.abs(wy).max(axis=1)).astype(np.int16)

    m1 = math.pi - np.abs(dx)
    m2 = math.pi - np.abs(dy)
    min_margin = np.minimum(m1.min(axis=(1, 2)), m2.min(axis=(1, 2)))
    counts = np.empty((B, len(eps_grid)), dtype=np.int32)
    for k, eps in enumerate(eps_grid):
        counts[:, k] = (m1 < eps).sum(axis=(1, 2)) + (m2 < eps).sum(axis=(1, 2))

    # spin-wave covariates: global phase-gradient sums per direction
    sumcos_x = np.cos(dx).sum(axis=(1, 2), dtype=np.float64)
    sumsin_x = np.sin(dx).sum(axis=(1, 2), dtype=np.float64)
    sumcos_y = np.cos(dy).sum(axis=(1, 2), dtype=np.float64)
    sumsin_y = np.sin(dy).sum(axis=(1, 2), dtype=np.float64)

    return dict(q_abs=q_abs, q_net=q_net,
                wx_med=wx_med, wy_med=wy_med,
                wx_mean=wx_mean, wy_mean=wy_mean,
                wx0=wx[:, 0].astype(np.int16), wy0=wy[:, 0].astype(np.int16),
                ndis_x=ndis_x, ndis_y=ndis_y, wmax_row=wmax_row,
                min_margin=min_margin.astype(np.float32),
                margin_counts=counts,
                sumcos_x=sumcos_x, sumsin_x=sumsin_x,
                sumcos_y=sumcos_y, sumsin_y=sumsin_y,
                int_dev=np.full(B, int_dev, dtype=np.float32))


# ----------------------------------------------------------------------
# Streaming reader for one member of a compressed .npz (RAM-bounded)
# ----------------------------------------------------------------------

def _read_exact(fp, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = fp.read(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def iter_npz_member(path, member, block_rows=1024):
    """Yield (start_row, ndarray block) for an npz member without loading it
    fully.  Works for C-order arrays written by np.savez_compressed."""
    name = member if member.endswith('.npy') else member + '.npy'
    with zipfile.ZipFile(path) as zf:
        with zf.open(name) as fp:
            version = np.lib.format.read_magic(fp)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(fp)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(fp)
            else:
                raise ValueError(f'unsupported npy version {version}')
            if fortran:
                raise ValueError('fortran-order member not supported')
            n = shape[0]
            row_elems = int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else 1
            row_bytes = row_elems * dtype.itemsize
            for start in range(0, n, block_rows):
                k = min(block_rows, n - start)
                raw = _read_exact(fp, k * row_bytes)
                if len(raw) != k * row_bytes:
                    raise IOError(f'short read in {path}:{name} at row {start}')
                arr = np.frombuffer(raw, dtype=dtype).reshape((k,) + tuple(shape[1:]))
                yield start, arr


def npz_member_shape(path, member):
    name = member if member.endswith('.npy') else member + '.npy'
    with zipfile.ZipFile(path) as zf:
        with zf.open(name) as fp:
            version = np.lib.format.read_magic(fp)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(fp)
            else:
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(fp)
    return shape, dtype


# ----------------------------------------------------------------------
# PSIS Pareto k-hat (Zhang & Stephens 2009 posterior-mean fit; identical
# algebra to xy_snf/eta_channels.py:psis_khat, with the manuscript's
# "standard" tail rule M = ceil(min(0.2 N, 3 sqrt(N))) as the default).
# ----------------------------------------------------------------------

def psis_khat(logw, tail='standard'):
    logw = np.asarray(logw, dtype=np.float64)
    x = np.sort(np.exp(logw - logw.max()))
    N = len(x)
    if tail == 'standard':
        n_tail = int(math.ceil(min(0.2 * N, 3.0 * math.sqrt(N))))
    else:
        n_tail = max(int(N * float(tail)), 25)
    n_tail = min(max(n_tail, 5), N - 1)
    y = x[-n_tail:] - x[-n_tail - 1]
    y = np.sort(y[y > 0])
    n = len(y)
    if n < 5:
        return float('nan')
    m = 30 + int(math.sqrt(n))
    b = 1 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))
    b /= 3.0 * y[int(n / 4 + 0.5) - 1]
    b += 1.0 / y[-1]
    k = np.log1p(-b[:, None] * y).mean(axis=1)
    ll = n * (np.log(-(b / k)) - k - 1)
    w = np.exp(ll - ll.max())
    w /= w.sum()
    b_post = float(np.sum(b * w))
    k_post = float(np.log1p(-b_post * y).mean())
    return (n * k_post + 0.5 * 10) / (n + 10)


# ----------------------------------------------------------------------
# Weight / dependence statistics
# ----------------------------------------------------------------------

def weight_summary(W):
    """Stable self-normalized weight summary (matches equal-ESS postprocess)."""
    logw = -np.asarray(W, dtype=np.float64)
    a = np.exp(logw - logw.max())
    s = float(a.sum())
    p = a / s
    ess = s * s / float(np.dot(a, a))
    k = max(1, int(math.ceil(0.01 * p.size)))
    return {'N': int(p.size), 'ESS_abs': ess, 'ESS_frac': ess / p.size,
            'max_weight': float(p.max()),
            'top10_mass': float(np.partition(p, -min(10, p.size))[-min(10, p.size):].sum()),
            'top100_mass': float(np.partition(p, -min(100, p.size))[-min(100, p.size):].sum()),
            'top1pct_mass': float(np.partition(p, -k)[-k:].sum())}


def norm_weights(W):
    logw = -np.asarray(W, dtype=np.float64)
    a = np.exp(logw - logw.max())
    return a / a.sum()


def _avg_ranks(v):
    """Average ranks (1-based) with tie handling, fully vectorized."""
    v = np.asarray(v, dtype=np.float64)
    order = np.argsort(v, kind='mergesort')
    sv = v[order]
    _, inv_sorted, cnt = np.unique(sv, return_inverse=True,
                                   return_counts=True)
    ends = np.cumsum(cnt)
    starts = ends - cnt
    avg = 0.5 * (starts + ends - 1) + 1.0
    r = np.empty(len(v), dtype=np.float64)
    r[order] = avg[inv_sorted]
    return r


def mann_whitney_z(a, b):
    """Two-sided Mann-Whitney U z-score (normal approx., tie-corrected)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return float('nan'), float('nan')
    allv = np.concatenate([a, b])
    ranks = _avg_ranks(allv)
    r1 = ranks[:n1].sum()
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    _, cnt = np.unique(allv, return_counts=True)
    tie = float((cnt.astype(np.float64) ** 3 - cnt).sum())
    n = n1 + n2
    var = n1 * n2 / 12.0 * ((n + 1) - tie / (n * (n - 1)))
    if var <= 0:
        return float('nan'), float('nan')
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return float(z), float(p)


def spearman_rho(x, y):
    """Spearman rank correlation (ties -> average ranks)."""
    rx = _avg_ranks(x)
    ry = _avg_ranks(y)
    rx -= rx.mean(); ry -= ry.mean()
    den = math.sqrt(float((rx * rx).sum()) * float((ry * ry).sum()))
    return float((rx * ry).sum() / den) if den > 0 else float('nan')


def block_boot_stat(stat_fn, arrays, block_ids, n_boot=400, seed=0):
    """Block bootstrap over unique block ids.  arrays: tuple of 1D arrays."""
    rng = np.random.default_rng(seed)
    ids = np.unique(block_ids)
    idx_of = {b: np.where(block_ids == b)[0] for b in ids}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(ids, size=len(ids), replace=True)
        sel = np.concatenate([idx_of[b] for b in pick])
        out.append(stat_fn(*[a[sel] for a in arrays]))
    return np.asarray(out, dtype=np.float64)
