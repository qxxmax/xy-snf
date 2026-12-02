#!/usr/bin/env python3
r"""Retrain the L=128 SNF (beta_tar=1.12, gap=0.10) with the adaptive schedule.

PURPOSE
    The published linear-schedule L=128 model gives ESS_frac = 0.0041 on the
    unified-protocol 100k sample (configs_eta_v2/summary_L128_snf.json).  The
    L=96 A/B showed adaptive + lambda_varw=0.2 raises ESS 0.0348 -> 0.0476
    at equal n_step; this run applies the same recipe at L=128 to rescue the
    weakest point of the eta ladder.

    Thin wrapper around the EXISTING matrix_o2_adaptive.py (invoked in-process
    via its own argparse main, so hyperparameters and checkpoint format are
    identical to the L=96 runs): schedule=adaptive, lambda_varw=0.2, O2 only,
    production hyperparams (n_step=64, batch=96, N_era=25, N_epoch=6,
    lr=3e-3, shells=NN1,NN4, smearing_steps=2, rho_max=0.24), seed=0.

INPUTS
    None on disk (thermalizes its own prior pool).  Optional CLI overrides:
    --lambda_varw, --seed, --min_free_mib (everything else is pinned).

OUTPUTS
    ckpts_matrix_adaptive_L128\snf_O2_local_adaptive_lam0.2_L128_bt1.120_g0.100.pt
    matrix_v3_L128_ada.json   (cell metrics: ESS_frac, var(W), train history)

EXPECTED RUNTIME (GPU)
    L=96 adaptive O2-only took 7345 s; scaling by (128/96)^2 gives ~3.6 h,
    plus a few minutes for the sigma_E schedule scan.  Budget ~4 h.

GPU-or-CPU: GPU (VRAM-gated here before matrix_o2_adaptive is entered).

LAUNCH (from anywhere; the script chdirs to the repo root):
    C:\Users\mxq\miniconda3\envs\torch_env\python.exe ^
        staging_next_experiments\retrain_l128_adaptive.py
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

from snf_xy.vram_gate import wait_for_vram
import matrix_o2_adaptive

CKPT_DIR = 'ckpts_matrix_adaptive_L128'
OUT_JSON = 'matrix_v3_L128_ada.json'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lambda_varw', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--min_free_mib', type=int, default=6000)
    args = ap.parse_args()

    ckpt = os.path.join(
        CKPT_DIR,
        f'snf_O2_local_adaptive_lam{args.lambda_varw:g}_L128_bt1.120_g0.100.pt')
    if os.path.exists(ckpt) and os.path.exists(OUT_JSON):
        print(f'[skip] {ckpt} and {OUT_JSON} already exist', flush=True)
        return

    wait_for_vram(min_free_mib=args.min_free_mib, poll_s=60)

    # Delegate to the existing production script with pinned arguments.
    sys.argv = [
        'matrix_o2_adaptive.py',
        '--L', '128',
        '--beta_tars', '1.12',
        '--gaps', '0.10',
        '--n_step', '64',
        '--schedule', 'adaptive',
        '--lambda_varw', str(args.lambda_varw),
        '--methods', 'O2',
        '--seed', str(args.seed),
        '--out', OUT_JSON,
        '--ckpt_dir', CKPT_DIR,
    ]
    matrix_o2_adaptive.main()
    print(f'[done] expected ckpt: {ckpt}', flush=True)


if __name__ == '__main__':
    main()
