#!/usr/bin/env python3
"""One-cell XY/SNF v2 evidence run.

This script is meant to be copied into ``D:/thermohmcsnf2d/xy_snf`` and run
there.  It complements ``matrix_o2.py`` by saving the trained checkpoint,
training ESS evolution, reweighted physical observables, and a small sample of
terminal configurations for one representative beta window.
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from snf_xy import flow as fw
from snf_xy import physics as P
from snf_xy.mc_local import init_update_local, local_sweep, local_thermalize
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.physics import XYAction
from snf_xy.smearing import XYStoutSmearing
from snf_xy.smearing_o2 import XYStoutSmearingO2


def ess_from_w_np(W):
    lw = -W
    lw = lw - lw.max()
    w = np.exp(lw)
    ess = (w.sum() ** 2) / np.square(w).sum()
    return float(ess / len(W)), w / w.sum()


def weighted_observables(W, raw, beta, V):
    ess_frac, w = ess_from_w_np(W)
    def wmean(name):
        return float(np.sum(w * raw[name]))

    lw = -W
    log_mean_exp = float(lw.max() + np.log(np.exp(lw - lw.max()).mean()))
    M = raw["_M"]
    E = raw["_E"]
    m1 = float(np.sum(w * M))
    e1 = float(np.sum(w * E))
    return {
        "ESS_frac": ess_frac,
        "W_mean": float(W.mean()),
        "W_var": float(W.var()),
        "dF": -log_mean_exp,
        "energy": wmean("energy"),
        "mag": wmean("mag"),
        "hel": wmean("hel"),
        "vortex": wmean("vortex"),
        "chi": float(beta * V * (np.sum(w * M * M) - m1 ** 2)),
        "cv": float(beta ** 2 / V * (np.sum(w * E * E) - e1 ** 2)),
    }, w


def run_suffix(args):
    parts = []
    if getattr(args, "seed", None) is not None:
        parts.append(f"seed{args.seed}")
    if getattr(args, "tag", ""):
        parts.append(args.tag)
    return "" if not parts else "_" + "_".join(parts)


def make_flow(method, L, device, dtype, betas, action, update, args):
    if method == "NE":
        return fw.make_NED(betas, action, update, device)

    if method == "NN1":
        def sf():
            return XYStoutSmearing(
                L, L, 2, device, dtype,
                smearing_steps=args.smearing_steps,
                rho_max=args.rho_max,
            )
    elif method == "O2":
        shells = tuple(args.shells.split(","))
        def sf():
            return XYStoutSmearingO2(
                L, L, 2, device, dtype,
                smearing_steps=args.smearing_steps,
                shells=shells,
                rho_max_total=args.rho_max,
            )
    else:
        raise ValueError(method)
    return fw.make_SNF(betas, action, update, sf, device)


def train_flow(flow, method, pool, action, beta0, refresh, args, device):
    if method == "NE":
        return [], pool, 0.0

    opt = torch.optim.Adam(flow.parameters(), lr=args.base_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=args.N_era * args.N_epoch,
        eta_min=args.base_lr * 0.05,
    )
    history = []
    step = 0
    t0 = time.time()
    for era in range(args.N_era):
        for _ in range(args.N_epoch):
            if step % args.refresh_every == 0:
                with torch.no_grad():
                    pool = refresh(pool, beta0)
            idx = torch.randint(0, pool.shape[0], (args.batch,), device=device)
            x = pool[idx]
            s0 = action(x, beta0).detach()
            opt.zero_grad()
            _, w, *_ = flow(x, s0)
            loss = w.mean()
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(flow.parameters(), args.grad_clip)
                opt.step()
            sched.step()
            step += 1

        with torch.no_grad():
            _, ess = flow.compute_metrics(w)
        rec = {
            "era": era,
            "step": step,
            "loss": float(loss.detach().item()),
            "W_var": float(w.var().detach().item()),
            "ESS": float(ess.detach().item()),
            "lr": float(opt.param_groups[0]["lr"]),
            "elapsed_s": float(time.time() - t0),
        }
        history.append(rec)
        if era % args.log_every == 0 or era == args.N_era - 1:
            print(
                f"  [{method}] era {era:3d}/{args.N_era}: "
                f"<W>={rec['loss']:.3f} varW={rec['W_var']:.3f} "
                f"ESS={rec['ESS']:.4f} {rec['elapsed_s']:.0f}s",
                flush=True,
            )
    return history, pool, time.time() - t0


@torch.no_grad()
def evaluate_flow(flow, method, pool, action, beta0, beta_tar, refresh, args, device):
    works = []
    raw = {k: [] for k in ["energy", "mag", "hel", "vortex", "_M", "_E"]}
    cfg_chunks = []
    cfg_work = []

    for i in range(args.n_meas):
        if i % args.refresh_every == 0:
            pool = refresh(pool, beta0)
        idx = torch.randint(0, pool.shape[0], (args.eval_batch,), device=device)
        x = pool[idx]
        s0 = action(x, beta0)
        xo, w, *_ = flow(x, s0)
        works.append(w.detach().cpu().numpy())

        d = {
            "energy": P.energy_density(xo).detach().cpu().numpy(),
            "mag": P.magnetization(xo).detach().cpu().numpy(),
            "hel": P.helicity_modulus(xo, beta_tar).detach().cpu().numpy(),
            "vortex": P.vortex_density(xo).detach().cpu().numpy(),
            "_M": P.magnetization(xo).detach().cpu().numpy(),
            "_E": P.internal_energy_total(xo).detach().cpu().numpy(),
        }
        for k, v in d.items():
            raw[k].append(v)

        if sum(len(c) for c in cfg_chunks) < args.save_configs:
            n_take = min(args.save_configs - sum(len(c) for c in cfg_chunks), xo.shape[0])
            cfg_chunks.append(xo[:n_take].detach().cpu().numpy().astype(np.float32))
            cfg_work.append(w[:n_take].detach().cpu().numpy().astype(np.float32))

    W = np.concatenate(works)
    raw = {k: np.concatenate(v) for k, v in raw.items()}
    obs, weights = weighted_observables(W, raw, beta_tar, args.L * args.L)
    obs.update({"N": int(len(W)), "method": method})

    cfg_path = ""
    if args.save_configs > 0 and cfg_chunks:
        cfg_path = os.path.join(
            args.config_dir,
            f"cfg_L{args.L}_bt{beta_tar:.3f}_g{args.beta_tar - args.beta0:.3f}_{method}{run_suffix(args)}.npz",
        )
        np.savez_compressed(
            cfg_path,
            theta=np.concatenate(cfg_chunks, axis=0),
            work=np.concatenate(cfg_work, axis=0),
            beta0=np.array([beta0], dtype=np.float32),
            beta_tar=np.array([beta_tar], dtype=np.float32),
            method=np.array([method]),
        )
    obs["config_path"] = cfg_path
    obs["weight_min"] = float(weights.min())
    obs["weight_max"] = float(weights.max())
    return obs, pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--L", type=int, default=64)
    ap.add_argument("--beta0", type=float, default=1.02)
    ap.add_argument("--beta_tar", type=float, default=1.12)
    ap.add_argument("--n_step", type=int, default=64)
    ap.add_argument("--methods", default="NE,NN1,O2")
    ap.add_argument("--smearing_steps", type=int, default=2)
    ap.add_argument("--shells", default="NN1,NN4")
    ap.add_argument("--rho_max", type=float, default=0.24)
    ap.add_argument("--n_or", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--eval_batch", type=int, default=64)
    ap.add_argument("--pool", type=int, default=192)
    ap.add_argument("--n_meas", type=int, default=40)
    ap.add_argument("--N_era", type=int, default=25)
    ap.add_argument("--N_epoch", type=int, default=6)
    ap.add_argument("--base_lr", type=float, default=3e-3)
    ap.add_argument("--grad_clip", type=float, default=5.0)
    ap.add_argument("--refresh_every", type=int, default=4)
    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--save_configs", type=int, default=32)
    ap.add_argument("--out_dir", default="matrix_v2_20260607")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    dtype = torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else "cpu"
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    args.ckpt_dir = os.path.join(args.out_dir, "ckpts")
    args.config_dir = os.path.join(args.out_dir, "configs")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.config_dir, exist_ok=True)

    action = XYAction(2)
    update = init_update_local(args.L, args.L, device, dtype, n_or=args.n_or)
    masks = checkerboard_masks(args.L, args.L, device, dtype)
    delta0 = min(math.pi, 2.0 / max(args.beta0, 0.2))
    refresh = lambda pl, b: local_sweep(pl, b, 1.0, delta0, masks, n_or=1)
    betas = torch.linspace(
        args.beta0 + (args.beta_tar - args.beta0) / args.n_step,
        args.beta_tar,
        args.n_step,
        device=device,
        dtype=dtype,
    )

    print(
        f"\n=== XY/SNF v2 one-cell evidence: L={args.L}, "
        f"beta {args.beta0}->{args.beta_tar}, methods={args.methods} ===",
        flush=True,
    )
    pool0 = local_thermalize(
        args.pool,
        args.L,
        args.beta0,
        1.0,
        device,
        dtype,
        n_therm=max(800, 30 * args.L),
        n_or=2,
    )

    out = {
        "config": vars(args),
        "L": args.L,
        "beta0": args.beta0,
        "beta_tar": args.beta_tar,
        "gap": args.beta_tar - args.beta0,
        "n_step": args.n_step,
        "methods": {},
    }

    for method in [m.strip() for m in args.methods.split(",") if m.strip()]:
        print(f"\n[{method}] train/eval", flush=True)
        pool = pool0.clone()
        flow = make_flow(method, args.L, device, dtype, betas, action, update, args)
        history, pool, train_time = train_flow(flow, method, pool, action, args.beta0, refresh, args, device)

        ckpt_path = ""
        if method != "NE":
            ckpt_path = os.path.join(
                args.ckpt_dir,
                f"snf_v2_L{args.L}_bt{args.beta_tar:.3f}_g{args.beta_tar - args.beta0:.3f}_{method}{run_suffix(args)}.pt",
            )
            torch.save(
                {
                    "flow_state": flow.state_dict(),
                    "method": method,
                    "history": history,
                    "config": vars(args),
                },
                ckpt_path,
            )

        obs, pool = evaluate_flow(flow, method, pool, action, args.beta0, args.beta_tar, refresh, args, device)
        hist_path = os.path.join(
            args.out_dir,
            f"history_L{args.L}_bt{args.beta_tar:.3f}_g{args.beta_tar - args.beta0:.3f}_{method}{run_suffix(args)}.json",
        )
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        obs.update({
            "train_time_s": float(train_time),
            "history_path": hist_path,
            "ckpt_path": ckpt_path,
            "n_params": int(sum(p.numel() for p in flow.parameters())),
        })
        out["methods"][method] = obs
        print(
            f"  {method}: ESS={obs['ESS_frac']:.5f} varW={obs['W_var']:.3f} "
            f"E={obs['energy']:.5f} mag={obs['mag']:.5f} "
            f"chi={obs['chi']:.3f} Cv={obs['cv']:.3f}",
            flush=True,
        )

    out_path = os.path.join(
        args.out_dir,
        f"matrix_v2_L{args.L}_bt{args.beta_tar:.3f}_g{args.beta_tar - args.beta0:.3f}{run_suffix(args)}.json",
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
