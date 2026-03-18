"""
Template — Heatmap
===================
Basic annotated heatmap built on seaborn.heatmap, with custom colour-map
support drawn from the standard 6-palette library.

Applicable scenarios:
  - Correlation matrices
  - Confusion matrices
  - Feature-feature interaction grids
  - Any 2-D numeric table that benefits from colour encoding

Usage:
  1. Prepare a pandas DataFrame or 2-D numpy array.
  2. Call plot_heatmap(ax, data, ...).
  3. Adjust cmap, annot, fmt, vmin/vmax as needed.

Dependencies: numpy, matplotlib, seaborn, pandas
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

# ============================= GLOBAL STYLE =================================

plt.rcParams.update({
    'font.family': 'Liberation Serif',
    'axes.linewidth': 1.2,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
})

# ============================= STYLE CONFIG =================================

TITLE_FONTSIZE = 14
LABEL_FONTSIZE = 12
TICK_FONTSIZE = 10
ANNOT_FONTSIZE = 9
CBAR_LABEL_FONTSIZE = 11

# ============================= PALETTES =====================================

PALETTES = {
    'coolwarm6': ['#4575b4', '#91bfdb', '#e0f3f8', '#fee090', '#fc8d59', '#d73027'],
    'viridis5':  ['#440154', '#3b528b', '#21918c', '#5ec962', '#fde725'],
    'cool4':     ['#4E79A7', '#59A14F', '#F28E2B', '#E15759'],
    'nature4':   ['#8ECFC9', '#FFBE7A', '#FA7F6F', '#82B0D2'],
    'blue_red3': ['#4575b4', '#f7f7f7', '#d73027'],
    'warm6':     ['#ffffbf', '#fee090', '#fdae61', '#f46d43', '#d73027', '#a50026'],
}

# ============================= HELPERS ======================================

def _make_cmap(palette='coolwarm6'):
    """Build a LinearSegmentedColormap from a named palette or return as-is."""
    if isinstance(palette, str) and palette in PALETTES:
        colors = PALETTES[palette]
        return LinearSegmentedColormap.from_list('custom', colors, N=256)
    # Fall back: treat as a matplotlib colormap name
    return palette

# ============================= CORE FUNCTION ================================

def plot_heatmap(ax, data, title=None, cmap='coolwarm6',
                 annot=True, fmt='.2f', cbar=True,
                 vmin=None, vmax=None, center=None,
                 xticklabels=True, yticklabels=True,
                 linewidths=0.5, linecolor='white',
                 cbar_label=None, mask=None,
                 square=False):
    """
    Draw an annotated heatmap on *ax*.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    data : pd.DataFrame or 2-D array-like
    title : str or None
    cmap : str — key in PALETTES or any matplotlib cmap name
    annot : bool — annotate cells with numeric values
    fmt : str — format string for annotations
    cbar : bool — show colour bar
    vmin, vmax : float or None — colour scale limits
    center : float or None — value at which to centre the colour map
    xticklabels, yticklabels : bool or list
    linewidths : float — width of lines between cells
    linecolor : str — colour of lines between cells
    cbar_label : str or None — label for colour bar
    mask : array-like bool or None — cells to mask (e.g. upper triangle)
    square : bool — force square cells
    """
    colormap = _make_cmap(cmap)

    cbar_kws = {}
    if cbar_label:
        cbar_kws['label'] = cbar_label

    sns.heatmap(data, ax=ax, cmap=colormap, annot=annot, fmt=fmt,
                cbar=cbar, vmin=vmin, vmax=vmax, center=center,
                xticklabels=xticklabels, yticklabels=yticklabels,
                linewidths=linewidths, linecolor=linecolor,
                annot_kws={'fontsize': ANNOT_FONTSIZE},
                cbar_kws=cbar_kws, mask=mask, square=square)

    ax.tick_params(labelsize=TICK_FONTSIZE)

    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE, pad=10)

    # Colour-bar tick styling
    if cbar and ax.collections:
        cbar_obj = ax.collections[0].colorbar
        if cbar_obj is not None:
            cbar_obj.ax.tick_params(labelsize=TICK_FONTSIZE)
            if cbar_label:
                cbar_obj.set_label(cbar_label, fontsize=CBAR_LABEL_FONTSIZE)

# ============================= DEMO DATA ====================================

def _demo_data():
    """Generate a 6x6 correlation-style matrix for demonstration."""
    np.random.seed(42)
    columns = ['BMI', 'Age', 'SBP', 'DBP', 'FPG', 'HbA1c']
    raw = np.random.randn(100, 6)
    # inject mild correlations
    raw[:, 1] = raw[:, 0] * 0.6 + raw[:, 1] * 0.4
    raw[:, 3] = raw[:, 2] * 0.8 + raw[:, 3] * 0.2
    df = pd.DataFrame(raw, columns=columns)
    corr = df.corr()
    return corr

# ============================= MAIN =========================================

if __name__ == '__main__':
    from pathlib import Path

    OUT = Path(r'E:\ccsx\files\process') / 'heatmap_demo.png'

    corr = _demo_data()

    # Upper-triangle mask (optional, demonstrate masking)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(7, 6))
    plot_heatmap(ax, corr,
                 title='Correlation Matrix',
                 cmap='coolwarm6',
                 annot=True, fmt='.2f',
                 vmin=-1, vmax=1, center=0,
                 mask=mask, square=True)
    fig.savefig(OUT, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'Saved -> {OUT}')
