#!/usr/bin/env python3
"""Reproducibility manifest: which script (re)generates each paper figure.

Until now the figure -> script -> data mapping lived only in conversation
notes.  This file makes it executable: `--list` prints the manifest,
`--only NAME` re-runs one figure's generator, no flag re-runs everything
that has its input data present.  All generators are the EXISTING scripts;
nothing is redefined here, so outputs are bit-identical to the published
ones (up to sampling noise in scripts that resample).

Run inside d:/thermohmcsnf2d/xy_snf with the torch_env python.  Figures are
written to figures_prd/; copy to the LaTeX project's figures/ manually (or
with --sync-zip) so accidental regeneration never silently changes the
paper.
"""
import argparse
import os
import subprocess
import sys

# figure name (as used in the LaTeX project) -> (script, data dependencies)
MANIFEST = {
    # ---- main text ----
    'fig_vortex_gallery':      ('plot_vortex_gallery_snf.py',
                                ['ckpts_matrix_L16/']),
    'fig_span':                ('make_prd_figures.py',
                                ['span_smc_L*.json']),
    'fig_bkt_scaling':         ('make_prd_figures.py',
                                ['span_smc_L*.json']),
    'fig_crooks_evolution':    ('make_prd_figures.py',
                                ['crooks_overlap_L16.npz',
                                 'crooks_overlap_v3_L16.npz',
                                 'crooks_overlap_v3_wolff_L16.npz']),
    'fig_physics_observables': ('make_physics_curves.py',
                                ['eval_physics_L*.json', 'their_mc_*.json']),
    # ---- appendix: training ----
    'fig_kernel_training':         ('make_prd_figures.py',
                                    ['train_cluster_vs_local_L16_ns64_v3.json']),
    'fig_kernel_training_scaling': ('make_prd_figures.py',
                                    ['train_cluster_vs_local_L16_ns64_v3.json']),
    'fig_xy_ess_scaling':          ('plot_xy_results.py', ['matrix_o2_L*.json']),
    'fig_xy_train_trajectories':   ('plot_xy_results.py', ['matrix_o2_L*.json']),
    # ---- appendix: diagnostics ----
    'fig_app_autocorr_rho':    ('plot_autocorr_rho.py', ['tau_int_series_L*.npz']),
    'fig_app_tau_int':         ('_plot_tau.py', ['tau_int_chains.json']),
    'fig_app_obs_errors_RO':   ('_run_plots.py', ['eval_physics_L*.json']),
    'fig_app_cost_efficiency': ('_run_plots.py', ['diag_paired_L*.npz']),
    'fig_app_block_plateau':   ('_run_plots.py', ['diag_paired_L*.npz']),
    'fig_app_convergence':     ('plot_convergence.py', ['configs_eta/']),
    'fig_app_span_observables': ('_run_plots.py',
                                 ['span_smc_L*.json', 'their_mc_*.json']),
    'fig_app_bkt_scaling':     ('plot_bkt_peakscan.py',
                                ['span_smc_peakscan_L*.json']),
    'fig_app_eta_precise':     ('plot_eta.py', ['eta_fixed_bkt.json']),
    # helicity numbers are inlined in the script (from helicity_from_configs.py)
    'fig_app_helicity':        ('helicity_fit_plot.py', []),
    # ---- appendix tables (LaTeX .tex, not figures, but same idea) ----
    'tables_stepcount_tauint_diagerr': ('gen_appendix_tables.py',
                                        ['eval_physics_L*.json',
                                         'tau_int_chains.json']),
}

ZIP_FIGDIR = os.path.join('..', '_snfxy_zip', 'figures')


def deps_present(deps):
    import glob
    missing = []
    for d in deps:
        if d.endswith('/'):
            if not os.path.isdir(d.rstrip('/')):
                missing.append(d)
        elif not glob.glob(d):
            missing.append(d)
    return missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true', help='print manifest only')
    ap.add_argument('--only', type=str, default=None,
                    help='regenerate a single figure by manifest name')
    ap.add_argument('--sync-zip', action='store_true',
                    help='after generating, copy PDFs into the LaTeX project')
    args = ap.parse_args()

    if args.list:
        w = max(len(k) for k in MANIFEST)
        for name, (script, deps) in MANIFEST.items():
            miss = deps_present(deps)
            status = 'ok' if not miss else f'MISSING {miss}'
            print(f'{name:<{w}}  <- {script:<28} [{status}]')
        return

    names = [args.only] if args.only else list(MANIFEST)
    scripts = []
    for n in names:
        if n not in MANIFEST:
            sys.exit(f'unknown figure {n!r}; use --list to see the manifest')
        script, deps = MANIFEST[n]
        miss = deps_present(deps)
        if miss:
            print(f'skip {n}: missing inputs {miss}')
            continue
        if script not in scripts:
            scripts.append(script)

    for script in scripts:
        print(f'--- running {script} ---', flush=True)
        r = subprocess.run([sys.executable, script])
        if r.returncode != 0:
            print(f'!! {script} exited with {r.returncode}')

    if args.sync_zip and os.path.isdir(ZIP_FIGDIR):
        import shutil
        import glob
        n = 0
        for p in glob.glob(os.path.join('figures_prd', 'fig_*.pdf')):
            dst = os.path.join(ZIP_FIGDIR, os.path.basename(p))
            if os.path.exists(dst):
                shutil.copy2(p, dst)
                n += 1
        print(f'synced {n} PDFs into {ZIP_FIGDIR}')


if __name__ == '__main__':
    main()
