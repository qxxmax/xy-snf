"""Torch versions of the sector observables (GPU scripts).

Conventions identical to sector_common.py (numpy) and snf_xy/physics.py.
"""
import math

import torch

TWO_PI = 2.0 * math.pi


def wrap_t(a):
    return (a + math.pi) % TWO_PI - math.pi


def link_diffs_t(th):
    dx = wrap_t(torch.roll(th, -1, dims=2) - th)
    dy = wrap_t(torch.roll(th, -1, dims=1) - th)
    return dx, dy


def plaq_q_t(dx, dy):
    plaq = dx + torch.roll(dy, -1, dims=2) - torch.roll(dx, -1, dims=1) - dy
    return torch.round(plaq / TWO_PI).to(torch.int16)


def winding_labels_t(dx, dy):
    wx = torch.round(dx.sum(dim=2) / TWO_PI).to(torch.int16)   # (B, L) rows
    wy = torch.round(dy.sum(dim=1) / TWO_PI).to(torch.int16)   # (B, L) cols
    wx_med = wx.median(dim=1).values
    wy_med = wy.median(dim=1).values
    return wx, wy, wx_med, wy_med


def sector_stats_t(th, eps_grid):
    """Per-configuration sector summary; eps_grid: iterable of floats."""
    dx, dy = link_diffs_t(th)
    q = plaq_q_t(dx, dy)
    q_abs = q.abs().sum(dim=(1, 2)).to(torch.int32)
    q_net = q.sum(dim=(1, 2)).to(torch.int32)
    wx, wy, wx_med, wy_med = winding_labels_t(dx, dy)
    ndis_x = (wx != wx_med[:, None]).sum(dim=1).to(torch.int16)
    ndis_y = (wy != wy_med[:, None]).sum(dim=1).to(torch.int16)
    wmax_row = torch.maximum(wx.abs().max(dim=1).values,
                             wy.abs().max(dim=1).values).to(torch.int16)
    m1 = math.pi - dx.abs()
    m2 = math.pi - dy.abs()
    min_margin = torch.minimum(m1.amin(dim=(1, 2)), m2.amin(dim=(1, 2)))
    counts = torch.empty((th.shape[0], len(eps_grid)), dtype=torch.int32,
                         device=th.device)
    for k, eps in enumerate(eps_grid):
        counts[:, k] = ((m1 < eps).sum(dim=(1, 2))
                        + (m2 < eps).sum(dim=(1, 2))).to(torch.int32)
    return dict(q_abs=q_abs, q_net=q_net, wx_med=wx_med, wy_med=wy_med,
                wx0=wx[:, 0], wy0=wy[:, 0], ndis_x=ndis_x, ndis_y=ndis_y,
                wmax_row=wmax_row, min_margin=min_margin,
                margin_counts=counts)
