"""Matplotlib rcParams matching Physical Review D (PRD / Phys. Rev. journals)
figure standards.  Source: APS REVTeX 4 guidelines.

  - serif font (Times-like) at 8 pt body
  - axes labels at 9 pt, legend 7 pt, tick labels 7-8 pt
  - linewidths 0.6-0.9 pt
  - column widths: 3.4 in (single column, 86 mm), 7.1 in (double, 180 mm)
  - NO TITLES on figures themselves (all info goes in caption)
  - savefig: dpi 300, tight_layout

Usage:
    from prd_style import apply, ONE_COL, TWO_COL
    apply()
    fig, ax = plt.subplots(figsize=ONE_COL)
"""
import matplotlib as mpl
import matplotlib.pyplot as plt


# Physical column widths (inches).
ONE_COL_WIDTH = 3.404         # 86.4 mm
TWO_COL_WIDTH = 7.083         # 180.0 mm
GOLDEN = 0.6180339887

ONE_COL = (ONE_COL_WIDTH, ONE_COL_WIDTH * GOLDEN)
ONE_COL_SQUARE = (ONE_COL_WIDTH, ONE_COL_WIDTH * 0.85)
TWO_COL = (TWO_COL_WIDTH, TWO_COL_WIDTH * 0.42)
TWO_COL_TALL = (TWO_COL_WIDTH, TWO_COL_WIDTH * 0.55)
TWO_COL_2X2 = (TWO_COL_WIDTH, TWO_COL_WIDTH * 0.65)


def apply():
    """Apply PRD style rcParams (Times-serif, no titles, proper sizes)."""
    mpl.rcParams.update({
        # --- fonts (Times Roman + Computer Modern math) ---
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman No9 L',
                        'Liberation Serif', 'DejaVu Serif'],
        'font.size': 8.0,
        'mathtext.fontset': 'cm',
        'mathtext.default': 'rm',
        # --- axes ---
        'axes.titlesize': 8.0,         # if any title sneaks in keep it small
        'axes.labelsize': 9.0,
        'axes.linewidth': 0.6,
        'axes.spines.top': True,
        'axes.spines.right': True,
        'axes.grid': False,
        'axes.formatter.use_mathtext': True,
        # --- ticks ---
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'xtick.major.size': 3.0,
        'ytick.major.size': 3.0,
        'xtick.minor.size': 1.7,
        'ytick.minor.size': 1.7,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.minor.width': 0.5,
        'ytick.minor.width': 0.5,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'xtick.minor.visible': True,
        'ytick.minor.visible': True,
        # --- legend ---
        'legend.fontsize': 7.0,
        'legend.frameon': False,
        'legend.handlelength': 1.8,
        'legend.handletextpad': 0.5,
        'legend.columnspacing': 1.0,
        'legend.labelspacing': 0.3,
        'legend.borderaxespad': 0.4,
        # --- lines ---
        'lines.linewidth': 0.9,
        'lines.markersize': 3.2,
        'lines.markeredgewidth': 0.6,
        # --- error bars ---
        'errorbar.capsize': 1.8,
        # --- figure ---
        'figure.dpi': 110,
        'figure.constrained_layout.use': False,
        # --- savefig ---
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.02,
        'savefig.transparent': False,
    })


def remove_title(*axes):
    """Strip titles from a list of axes (PRD convention)."""
    for ax in axes:
        ax.set_title('')


# Standard colorblind-friendly palette (Wong 2011, used by APS-aware authors).
COLORS = {
    'blue':   '#0072B2',
    'red':    '#D55E00',
    'orange': '#E69F00',
    'green':  '#009E73',
    'sky':    '#56B4E9',
    'pink':   '#CC79A7',
    'yellow': '#F0E442',
    'black':  '#000000',
    'gray':   '#666666',
}
