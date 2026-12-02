"""Execute xy_snf_all_in_one.ipynb end-to-end (cells 0-21 only; skip the
per-L multi-hour GPU generation cells 22-27) to verify the whole
train -> diagnostics -> physics -> BKT pipeline still runs cleanly on
existing checkpoints / data files. Forces CPU to avoid GPU contention
with other running jobs (the L=16 demo is tiny, fine on CPU).
Saves an executed copy + dumps all figures as PNG for quick inspection.
"""
import os, sys, copy
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # force CPU, avoid GPU contention

import nbformat
from nbclient import NotebookClient

SRC = 'xy_snf_all_in_one.ipynb'
OUT = '_xy_snf_all_in_one_executed.ipynb'
KEEP_UPTO = 22  # keep cell indices [0, KEEP_UPTO) i.e. 0..21 inclusive

nb = nbformat.read(SRC, as_version=4)
print('total cells in source:', len(nb.cells))
nb.cells = nb.cells[:KEEP_UPTO]
print('cells kept for execution:', len(nb.cells))

client = NotebookClient(nb, timeout=1800, kernel_name='python3',
                         resources={'metadata': {'path': os.getcwd()}})
try:
    client.execute()
    status = 'OK'
except Exception as e:
    status = f'FAILED: {type(e).__name__}: {e}'
finally:
    nbformat.write(nb, OUT)

print('execution status:', status)

# quick per-cell error scan
n_err = 0
for i, c in enumerate(nb.cells):
    if c.cell_type != 'code':
        continue
    for o in c.get('outputs', []):
        if o.get('output_type') == 'error':
            n_err += 1
            print(f'--- cell {i} ERROR ---')
            print(o.get('ename'), o.get('evalue'))
print('cells with errors:', n_err)

# dump figures
try:
    import nbconvert
    from traitlets.config import Config
    from nbconvert.preprocessors import ExtractOutputPreprocessor
    c = Config()
    exporter = nbconvert.NotebookExporter(config=c)
    body, resources = exporter.from_notebook_node(nb, resources={'output_files_dir': 'nb_check_figs'})
    ep = ExtractOutputPreprocessor()
    ep.output_filename_template = '{unique_key}_{cell_index}_{index}{extension}'
    _, resources = ep.preprocess(nb, resources)
    os.makedirs('nb_check_figs', exist_ok=True)
    for fname, data in resources.get('outputs', {}).items():
        with open(os.path.join('nb_check_figs', os.path.basename(fname)), 'wb') as f:
            f.write(data)
    print('figures dumped:', len(resources.get('outputs', {})))
except Exception as e:
    print('figure dump skipped:', e)
