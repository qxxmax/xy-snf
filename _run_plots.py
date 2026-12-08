"""Render the article/appendix figures from xy_snf_all_in_one.ipynb on CPU only.
Forces CUDA off so the busy GPU is never touched. Executes the library-definition
cells + the pure-plotting cells, redirecting every plt.show() to a PDF in figs_appendix/.
GPU-heavy execution cells (demo/ckpt/per-L data gen) are skipped on purpose."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''     # never touch the contended GPU
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'figs_appendix'
os.makedirs(OUT, exist_ok=True)

nb = json.load(open('xy_snf_all_in_one.ipynb', encoding='utf-8'))
cells = nb['cells']

# friendly filename per (cell_idx, k-th figure in that cell)
NAME = {
    (13, 0): 'fig_app_obs_errors_RO.pdf',     # Fig A: sigma_O vs L + error ratio
    (15, 0): 'fig_app_autocorr.pdf',          # Fig C: rho(t)
    (15, 1): 'fig_app_block_plateau.pdf',     # Fig D: block-size plateau
    (15, 2): 'fig_app_cost_efficiency.pdf',   # Fig B: cost-normalized efficiency
    (19, 0): 'fig_app_span_observables.pdf',  # local-SMC span vs beta
    (21, 0): 'fig_app_bkt_scaling.pdf',       # BKT eta + pseudocritical
}

ns = {}
saved = []
cur = {'idx': -1, 'k': 0}
def _save_show(*a, **k):
    for num in plt.get_fignums():
        fig = plt.figure(num)
        key = (cur['idx'], cur['k'])
        fn = NAME.get(key, f'nb_cell{cur["idx"]}_{cur["k"]}.pdf')
        path = os.path.join(OUT, fn)
        fig.savefig(path, bbox_inches='tight')
        saved.append(path)
        cur['k'] += 1
    plt.close('all')
plt.show = _save_show   # module-level patch survives `import matplotlib.pyplot as plt`

DEFINE = [1, 2, 3, 4, 5, 6, 7]          # library defs (no GPU alloc; just imports/classes)
PLOTS = [13, 15, 16, 17, 19, 21]        # §15, §16, §16b, §16c, §17, §18

for idx in DEFINE + PLOTS:
    cur['idx'] = idx; cur['k'] = 0
    src = ''.join(cells[idx]['source'])
    print(f'\n========== exec cell [{idx}] ==========')
    try:
        exec(compile(src, f'<cell{idx}>', 'exec'), ns)
    except Exception as e:
        import traceback
        print(f'!! cell [{idx}] ERROR: {type(e).__name__}: {e}')
        traceback.print_exc()

print('\n==== SAVED FIGURES ====')
for s in saved:
    print(' ', s)
print(f'total: {len(saved)} figures in {OUT}/')
