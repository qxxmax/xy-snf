#!/usr/bin/env python3
"""Write reproduce_xy_snf_paper_runall.ipynb (LF + cell ids)."""
from __future__ import annotations

import uuid
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
PAPER = Path(r"C:\Users\mxq\Desktop\xy_snf_prd") / "reproduce"


def _lines(text: str) -> list[str]:
    if text.endswith("\n"):
        text = text[:-1]
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def md(text: str):
    return {"cell_type": "markdown", "source": text}


def code(text: str):
    return {"cell_type": "code", "source": text}


def write_nb(path: Path, cells: list[dict]) -> None:
    nb_cells = []
    for c in cells:
        src = c["source"]
        cell = new_markdown_cell(src) if c["cell_type"] == "markdown" else new_code_cell(src)
        cell["id"] = uuid.uuid4().hex[:8]
        nb_cells.append(cell)
    nb = new_notebook(
        cells=nb_cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {
                "name": "python",
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "pygments_lexer": "ipython3",
            },
        },
    )
    with path.open("w", encoding="utf-8", newline="\n") as f:
        nbformat.write(nb, f)
    print(f"wrote {path} ({path.stat().st_size} bytes, {len(nb_cells)} cells)")


def cells():
    return [
        md(r"""# XY SNF paper reconstruction (one Run All)

Rebuilds **most published tables and figures** from archived JSON/TeX. It does not retrain production ensembles and does not change any physics algorithm.

Default Run All is minutes on CPU. Set `RUN_LIVE_SMOKE = True` only if you also want the short $L=16$ notebook (that path does **not** regenerate published digits).

Outputs: `reproduce/out_paper_runall/{tables,figures,reference,report.md}`.
The portable pack and `main.tex` are read-only.

Frozen numbers are asserted against `C:\Users\mxq\Desktop\xy_snf_prd\main.tex`. $L=128$ is a finite-sample warning: the empirical tail makes second-moment ESS diagnostics unstable at the present $N$. Banned phrases include "no ESS" and "infinite variance".
"""),
        code(r'''import os, sys
from pathlib import Path

RUN_LIVE_SMOKE = False
STRICT = True

def _repro_dir():
    starts = []
    nb = globals().get("__vsc_ipynb_file__") or globals().get("__session__")
    if nb:
        starts.append(Path(str(nb)).resolve().parent)
    starts.append(Path.cwd().resolve())
    for start in starts:
        cur = start
        for _ in range(8):
            if (cur / "paper_runall.py").is_file():
                return cur
            if (cur / "reproduce" / "paper_runall.py").is_file():
                return cur / "reproduce"
            if cur.parent == cur:
                break
            cur = cur.parent
    fallback = Path(r"D:\thermohmcsnf2d\xy_snf\reproduce")
    if (fallback / "paper_runall.py").is_file():
        return fallback
    raise FileNotFoundError("paper_runall.py not found")

REPRO = _repro_dir()
if str(REPRO) not in sys.path:
    sys.path.insert(0, str(REPRO))
import paper_runall as pr
print("REPRO =", REPRO)
print("RUN_LIVE_SMOKE =", RUN_LIVE_SMOKE, " STRICT =", STRICT)
'''),
        md("## 1. Paths and preflight"),
        code(r'''nbfile = globals().get("__vsc_ipynb_file__")
pr.setup(nbfile)
pr.preflight()
pr.load_data()
'''),
        md("## 2. Frozen numbers (hard asserts)"),
        code(r'''pr.assert_frozen()
'''),
        md(r"""## 3. Tables

Sources (do not swap these):

- `tab:eta` high-stat ESS / $|m|$ from `eta_refit_v2.json`; $\widehat{k}$ from `psis_tail_audit.json`; $\Upsilon$ from `upsilon_snf_vs_ref_20260813.json`
- `tab:eta-channels` $L\le 96$ from `primary_no128_bootstrap.json` (fit + cov error); all-$L$ from `channel_robustness_current.json` bootstrap. Do not "unify" the two rows.
- `tab:varw-scaling` / $\alpha$ from `reanalysis_20260813.json` **OLS**, not WLS
- `tab:perf` from `eval_physics_L*.json` (screening $N$, not the high-stat stream)
- `tab:stepcount` TeX identity only
"""),
        code(r'''pr.tables()
'''),
        md("## 4. Figures"),
        code(r'''written = pr.figures()
print("figure artifacts:", len(written))
from IPython.display import Image, display
figdir = pr.PATHS["OUT"] / "figures"
shown = 0
for png in sorted(figdir.glob("*.png")):
    print(png.name)
    try:
        display(Image(filename=str(png)))
        shown += 1
    except Exception as e:
        print("display failed", e)
print("displayed", shown, "pngs; pdfs in", figdir)
'''),
        md(r"""## 5. Optional live $L=16$ smoke

Default off. Does not write published tables.
"""),
        code(r'''pr.live_smoke(RUN_LIVE_SMOKE)
if RUN_LIVE_SMOKE:
    print("For a real short train, open reproduce_xy_snf_L16_min.ipynb and run that notebook.")
'''),
        md("## 6. Report"),
        code(r'''try:
    pr.write_report()
except AssertionError as e:
    if STRICT:
        raise
    print("STRICT=False; hard fails recorded but not raised:", e)
print("OUT =", pr.PATHS["OUT"])
'''),
        md(r"""## Not in this Run All

- Production training and $L\ge 32$ sampling
- Raw `configs_eta` NPZ (not opened)
- Crooks/BAR development reverse path as a production $\Delta F$
- `fig_app_block` if `diag_paired_L*.npz` is absent (published PDF copied)
"""),
    ]


def main():
    dest = HERE / "reproduce_xy_snf_paper_runall.ipynb"
    write_nb(dest, cells())
    if PAPER.parent.is_dir():
        PAPER.mkdir(parents=True, exist_ok=True)
        (PAPER / dest.name).write_bytes(dest.read_bytes())
        print("copied", PAPER / dest.name)
    readme = HERE / "README.md"
    extra = (
        "\n| `reproduce_xy_snf_paper_runall.ipynb` | "
        "One Run All: rebuild tables/figures from archived JSON, assert `main.tex` digits. |\n"
    )
    text = readme.read_text(encoding="utf-8")
    if "paper_runall" not in text:
        readme.write_text(text.rstrip() + extra, encoding="utf-8")


if __name__ == "__main__":
    main()
