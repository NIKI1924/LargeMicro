"""
Template — Ridgeline (Joy) Plot
=================================
Overlapping density curves stacked vertically for comparing distributions
across multiple groups.  A visually striking alternative to boxplots.

Applicable scenarios:
  - Distribution comparison across many groups
  - Temporal distribution shifts
  - Survey response distributions

Features:
  - Gaussian KDE per group with fill
  - Configurable overlap between rows
  - Auto-sorted by median or custom order
  - Semi-open axes, 6 built-in palettes

Usage:
  1. Prepare data dict {group_name: values_array}.
  2. Call plot_ridgeline(ax, data, ...).

Dependencies: numpy, matplotlib, scipy
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

# ============================= GLOBAL STYLE =================================

plt.rcParams.update({
    'font.family': 'Liberation Serif',
    'axes.linewidth': 1.2,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
})

# ============================= STYLE CONSTANTS ==============================

TITLE_FONTSIZE   = 14
LABEL_FONTSIZE   = 12
TICK_FONTSIZE    = 11
DPI              = 300

# ============================= PALETTES =====================================

PALETTES = {
    'coolwarm6': ['#4575b4', '#91bfdb', '#e0f3f8', '#fee090', '#fc8d59', '#d73027'],
    'viridis5':  ['#440154', '#3b528b', '#21918c', '#5ec962', '#fde725'],
    'cool4':     ['#4E79A7', '#59A14F', '#F28E2B', '#E15759'],
    'nature4':   ['#8ECFC9', '#FFBE7A', '#FA7F6F', '#82B0D2'],
    'bright3':   ['#66C2A5', '#FC8D62', '#8DA0CB'],
    'paired6':   ['#A6CEE3', '#1F78B4', '#B2DF8A', '#33A02C', '#FB9A99', '#E31A1C'],
}

# ============================= CORE FUNCTION ================================

def plot_ridgeline(ax, data, title=None, palette='nature4', overlap=0.6,
                   fill_alpha=0.7, linewidth=1.5, sort_by_median=True,
                   xlabel=None, n_points=200, bw_method=None):
    """
    Draw a ridgeline (joy) plot.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    data : dict   {group_name: array_of_values}.
    title : str or None
    palette : str or list
    overlap : float   Vertical overlap factor (0 = no overlap).
    fill_alpha : float
    linewidth : float
    sort_by_median : bool   Sort groups by median ascending (bottom-up).
    xlabel : str or None
    n_points : int   KDE evaluation points.
    bw_method : str or float or None   Bandwidth for gaussian_kde.
    """
    pal = PALETTES.get(palette, PALETTES['nature4']) if isinstance(palette, str) else palette
    names = list(data.keys())
    arrays = [np.asarray(data[n], dtype=float) for n in names]

    if sort_by_median:
        order = np.argsort([np.median(a) for a in arrays])
        names  = [names[i] for i in order]
        arrays = [arrays[i] for i in order]

    # Global x-range
    all_vals = np.concatenate(arrays)
    x_min, x_max = all_vals.min(), all_vals.max()
    margin = (x_max - x_min) * 0.1
    x_grid = np.linspace(x_min - margin, x_max + margin, n_points)

    n_groups = len(names)
    colors = [pal[i % len(pal)] for i in range(n_groups)]

    for i, (name, arr) in enumerate(zip(names, arrays)):
        kde = gaussian_kde(arr, bw_method=bw_method)
        density = kde(x_grid)
        # Normalise peak to ~1 for consistent row height
        density = density / density.max()
        baseline = i * (1 - overlap)
        ax.fill_between(x_grid, baseline, baseline + density,
                        color=colors[i], alpha=fill_alpha, zorder=n_groups - i)
        ax.plot(x_grid, baseline + density,
                color=colors[i], linewidth=linewidth, zorder=n_groups - i + 1)

    # Y-axis: group labels
    y_ticks = [i * (1 - overlap) for i in range(n_groups)]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(names, fontsize=TICK_FONTSIZE)
    ax.tick_params(axis='x', labelsize=TICK_FONTSIZE)
    ax.tick_params(axis='y', length=0)

    ax.set_xlim(x_grid[0], x_grid[-1])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)

    if xlabel:
        ax.set_xlabel(xlabel, fontsize=LABEL_FONTSIZE)
    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight='bold', pad=10)

    return ax

# ============================= DEMO DATA ====================================

def _demo_data():
    """Generate 6 groups with shifted / spread distributions."""
    rng = np.random.default_rng(2024)
    data = {}
    for i, name in enumerate(['Group A', 'Group B', 'Group C',
                               'Group D', 'Group E', 'Group F']):
        mu = 3 + i * 1.2
        sigma = 0.8 + i * 0.15
        data[name] = rng.normal(mu, sigma, 200)
    return data

# ============================= MAIN =========================================

if __name__ == '__main__':
    data = _demo_data()
    fig, ax = plt.subplots(figsize=(10, 7))
    plot_ridgeline(ax, data, title='Distribution Comparison — Ridgeline',
                   palette='nature4', overlap=0.55, xlabel='Value')
    fig.tight_layout()
    out = r'E:\ccsx\files\process\ridgeline_demo.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved -> {out}')
