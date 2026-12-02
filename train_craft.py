#!/usr/bin/env python3
"""
CRAFT (per-block) training for the XY SNF, à la Bulgarelli-Cellini-Nada.

Standard end-to-end training backpropagates through every smearing layer
and every NED kernel for the full n_step depth.  At large L this requires
either a large batch (memory limited) or accepting noisy gradients.  CRAFT
side-steps the depth issue:

  1. start from prior at beta_0
  2. for each block n = 0, 1, ..., n_step-1:
       a. push the (frozen) flow through blocks 1..n-1 to obtain x_n;
       b. with ONLY block n's smearing parameters trainable, optimise
          <work_n>  where work_n is the *incremental* work added by
          block n (using the local detach-after-MC convention),
          training for `block_eras` x `block_epochs` mini-batches;
       c. freeze block n's parameters, refresh the cached x_{n+1} pool.

Because each block trains as a stand-alone 1-block flow, gradients never
chain through more than one MC kernel, so we can use very small batches
(e.g. 8-16) at any depth and any L.

Output: a checkpoint with the same `flow_state` schema as the end-to-end
training, plus a per-block training history.
"""
import argparse, math, os, time, json
import numpy as np
import torch
from snf_xy.physics import XYAction
from snf_xy.mc_local import init_update_local, local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks, NED_update
from snf_xy.smearing import XYStoutSmearing
from snf_xy import flow as fw


@torch.no_grad()
def push_through(layers, x, action, betas):
    """Run x through `layers` (frozen) up to (but not including) the given
    block index.  Returns the configuration after those layers and the
    cumulative (Q + logJ) so far."""
    Q = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
    lj = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
    for layer in layers:
        x, dQ, dlj = layer.forward(x)
        if isinstance(dQ, torch.Tensor): Q = Q + dQ
        lj = lj + dlj
    return x, Q, lj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--L', type=int, default=64)
    ap.add_argument('--beta0', type=float, default=0.85)
    ap.add_argument('--beta_tar', type=float, default=1.25)
    ap.add_argument('--n_step', type=int, default=64)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--pool', type=int, default=128)
    ap.add_argument('--block_eras', type=int, default=8)
    ap.add_argument('--block_epochs', type=int, default=6)
    ap.add_argument('--base_lr', type=float, default=3e-3)
    ap.add_argument('--ckpt_dir', type=str, default='ckpts_craft')
    ap.add_argument('--out', type=str, default='train_craft.json')
    args = ap.parse_args()

    dtype = torch.float32; torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.ckpt_dir, exist_ok=True)
    L, b0, bt = args.L, args.beta0, args.beta_tar
    action = XYAction(2)
    update = init_update_local(L, L, device, dtype, n_or=args.n_or)
    masks = checkerboard_masks(L, L, device, dtype)
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))

    print(f"\n=== CRAFT per-block training @ L={L}, beta {b0}->{bt}, "
          f"n_step={args.n_step}, smearing_steps={args.smearing_steps}, "
          f"batch={args.batch} ===")
    print("thermalising prior pool ...", flush=True)
    t0 = time.time()
    pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                              n_therm=max(800, 30 * L), n_or=2)
    print(f"  ready in {time.time()-t0:.0f}s")

    betas = torch.linspace(b0 + (bt - b0) / args.n_step, bt, args.n_step,
                            device=device, dtype=dtype)
    def sf():
        return XYStoutSmearing(L, L, 2, device, dtype,
                                 smearing_steps=args.smearing_steps)
    flow = fw.make_SNF(betas, action, update, sf, device)

    # Layer list is interleaved [smear_0, NED_0, smear_1, NED_1, ...]
    layers = list(flow.layers)
    n_layers_per_block = 2  # smearing + NED
    print(f"flow has {len(layers)} layers ({args.n_step} blocks of "
          f"{n_layers_per_block})\n")

    history = {'block': [], 'pre_varW_block': [], 'post_varW_block': [],
                'pre_W_mean': [], 'post_W_mean': [],
                'block_train_time_s': [],
                'config': {'L': L, 'beta0': b0, 'beta_tar': bt,
                            'n_step': args.n_step,
                            'smearing_steps': args.smearing_steps,
                            'batch': args.batch}}

    # ----------------------------------------------------------------------
    # Per-block training loop
    # ----------------------------------------------------------------------
    t_total = time.time()
    for blk in range(args.n_step):
        # The smearing layer of block blk is layers[2*blk]; the NED kernel is layers[2*blk+1].
        smearing_layer = layers[2 * blk]
        ned_layer = layers[2 * blk + 1]
        if not isinstance(smearing_layer, XYStoutSmearing):
            print(f"!! unexpected layer type at block {blk}: {type(smearing_layer)}")
            continue

        # Freeze ALL other smearing parameters first; only this block trains.
        for p in flow.parameters():
            p.requires_grad_(False)
        for p in smearing_layer.parameters():
            p.requires_grad_(True)

        prev_layers = layers[: 2 * blk]    # blocks 0..blk-1 (frozen)
        beta_blk = float(betas[blk])
        prev_beta = b0 if blk == 0 else float(betas[blk - 1])

        # baseline: <W_block> with current (init / freshly random) smearing
        with torch.no_grad():
            idx = torch.randint(0, pool.shape[0], (args.batch,), device=device)
            x0 = pool[idx]
            x_prev, Q_prev, lj_prev = push_through(prev_layers, x0, action, betas)
            # Block "work increment" = S_beta_blk(x_after_block) - S_prev(x_prev) - dQ - dlj
            x_after, dQ, dlj = smearing_layer.forward(x_prev.clone())
            x_after, dQ_n, dlj_n = ned_layer.forward(x_after)
            sW_pre = (action(x_after, beta_blk) - action(x_prev, prev_beta)
                       - (dQ if isinstance(dQ, torch.Tensor) else 0.0) - dlj
                       - dQ_n - dlj_n)
            pre_var = float(sW_pre.var().item())
            pre_mean = float(sW_pre.mean().item())

        opt = torch.optim.Adam(smearing_layer.parameters(), lr=args.base_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,
                            T_max=args.block_eras * args.block_epochs,
                            eta_min=args.base_lr * 0.05)

        t0 = time.time()
        for era in range(args.block_eras):
            for _ in range(args.block_epochs):
                # Refresh prior pool occasionally
                with torch.no_grad():
                    pool = local_sweep(pool, b0, 1.0, delta0, masks, n_or=1)
                idx = torch.randint(0, pool.shape[0], (args.batch,), device=device)
                x0 = pool[idx]
                # Push through frozen blocks (no_grad)
                with torch.no_grad():
                    x_prev, _, _ = push_through(prev_layers, x0, action, betas)
                # Run THIS block with grad through smearing only
                opt.zero_grad()
                x_smear, dQ_s, dlj_s = smearing_layer.forward(x_prev)
                x_after, dQ_n, dlj_n = ned_layer.forward(x_smear)
                # block work = s(beta_blk, x_after) - s(prev_beta, x_prev) - logJ - Q
                #            (the s_old we use is at prev_beta; this is what the
                #             full-flow accumulator does at this step)
                W_blk = (action(x_after, beta_blk)
                          - action(x_prev, prev_beta)
                          - (dQ_s if isinstance(dQ_s, torch.Tensor) else 0.0)
                          - dlj_s
                          - dQ_n
                          - dlj_n)
                loss = W_blk.mean()
                if not torch.isfinite(loss):
                    opt.zero_grad(); sched.step(); continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(smearing_layer.parameters(), 5.0)
                opt.step(); sched.step()
        block_time = time.time() - t0

        # post-training metric
        with torch.no_grad():
            idx = torch.randint(0, pool.shape[0], (args.batch,), device=device)
            x0 = pool[idx]
            x_prev, _, _ = push_through(prev_layers, x0, action, betas)
            x_after, dQ, dlj = smearing_layer.forward(x_prev.clone())
            x_after, dQ_n, dlj_n = ned_layer.forward(x_after)
            sW_post = (action(x_after, beta_blk) - action(x_prev, prev_beta)
                        - (dQ if isinstance(dQ, torch.Tensor) else 0.0) - dlj
                        - dQ_n - dlj_n)
            post_var = float(sW_post.var().item())
            post_mean = float(sW_post.mean().item())

        history['block'].append(blk)
        history['pre_varW_block'].append(pre_var)
        history['post_varW_block'].append(post_var)
        history['pre_W_mean'].append(pre_mean)
        history['post_W_mean'].append(post_mean)
        history['block_train_time_s'].append(block_time)
        if blk % max(1, args.n_step // 16) == 0 or blk == args.n_step - 1:
            print(f"  block {blk:3d}: var(W_blk) {pre_var:.3f} -> {post_var:.3f}  "
                  f"(<W_blk> {pre_mean:.3f} -> {post_mean:.3f})  "
                  f"{block_time:.1f}s",
                  flush=True)

    print(f"\nTotal training time: {time.time()-t_total:.0f}s")

    # ----------------------------------------------------------------------
    # Final eval: full-flow ESS / <W>
    # ----------------------------------------------------------------------
    print("\nFinal full-flow eval ...", flush=True)
    for p in flow.parameters(): p.requires_grad_(False)
    with torch.no_grad():
        Ws = []
        for _ in range(20):
            idx = torch.randint(0, pool.shape[0], (args.batch,), device=device)
            x = pool[idx]; s0 = action(x, b0)
            xo, w, *_ = flow(x, s0)
            Ws.append(w.cpu().numpy())
    W = np.concatenate(Ws)
    lw = -W; lw -= lw.max()
    wn = np.exp(lw); wn /= wn.sum()
    ess = (wn.sum() ** 2) / (wn ** 2).sum() / len(W)
    print(f"  full-flow <W>={W.mean():.3f}, var(W)={W.var():.3f}, ESS_frac={ess:.4f}")

    history['final_W_mean'] = float(W.mean())
    history['final_varW'] = float(W.var())
    history['final_ESS_frac'] = float(ess)
    history['total_time_s'] = time.time() - t_total

    # Save ckpt
    ckpt_path = os.path.join(args.ckpt_dir, f'snf_craft_L{L}_ns{args.n_step}.pt')
    torch.save({'flow_state': flow.state_dict(),
                'L': L, 'beta0': b0, 'beta_tar': bt,
                'n_step': args.n_step,
                'smearing_steps': args.smearing_steps,
                'kernel': 'local',
                'training': 'craft',
                'final_ESS_frac': float(ess),
                'final_varW': float(W.var())},
               ckpt_path)
    with open(args.out, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"saved ckpt -> {ckpt_path}")
    print(f"saved history -> {args.out}")


if __name__ == '__main__':
    main()
