"""
Template — Radar / Spider Chart
=================================
Radar (spider) chart for multi-dimensional comparison of methods.

Applicable scenarios:
  - Multi-criteria evaluation of competing approaches
  - Balanced scorecard / capability profiling
  - Feature importance radar across model variants
  - Any closed-polygon multi-axis comparison

Features:
  - Closed polygon with filled area per group
  - Automatic angle computation for any number of dimensions
  - Optional value annotations at each vertex
  - Creates its own polar figure; returns (fig, ax)
  - 6 built-in colour palettes

Usage:
  1. Prepare categories (dimension names) and groups dict
     {'method': [value_per_dimension]}
  2. Call fig, ax = plot_radar(categories, groups, ...)
  3. Or run directly to generate demo

Dependencies: numpy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt

# ============================= GLOBAL STYLE =================================

plt.rcParams.update({
    'font.family': 'Liberation Serif',
    'axes.linewidth': 1.2,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
})

# ============================= STYLE CONSTANTS ==============================

TITLE_FONTSIZE   = 14
TITLE_FONTWEIGHT = 'bold'
LABEL_FONTSIZE   = 12
TICK_FONTSIZE    = 11
LEGEND_FONTSIZE  = 10
VALUE_FONTSIZE   = 9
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


def plot_radar(categories, groups, title=None, palette='cool4',
               fill_alpha=0.15, line_width=2.0, show_values=False,
               value_fmt='.2f', ylim=None, figsize=(8, 8)):
    """
    Draw a radar / spider chart.

    Creates its own polar figure — does NOT take an existing Axes.

    Parameters
    ----------
    categories : list
        Dimension names displayed around the polygon.
    groups : dict
        {'method_name': [values_per_dimension]}.
        Every value list must have the same length as *categories*.
    title : str, optional
        Figure title.
    palette : str or list
        Key into PALETTES or a list of colours.
    fill_alpha : float
        Alpha of the filled polygon area.
    line_width : float
        Width of the polygon edge lines.
    show_values : bool
        Whether to annotate each vertex with its numeric value.
    value_fmt : str
        Format string for value annotations.
    ylim : tuple, optional
        Radial-axis limits (min, max).  Auto-computed if None.
    figsize : tuple
        Figure size in inches.

    Returns
    -------
    fig, ax : matplotlib Figure and polar Axes
    """
    colours = PALETTES.get(palette, palette) if isinstance(palette, str) else palette
    n_cats = len(categories)
    angles = np.linspace(0, 2 * np.pi, n_cats, endpoint=False).tolist()
    # Close the polygon
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=figsize, subplot_kw={'polar': True})

    # Category labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=LABEL_FONTSIZE)

    for i, (gname, vals) in enumerate(groups.items()):
        vals_closed = list(vals) + [vals[0]]
        colour = colours[i % len(colours)]
        ax.plot(angles, vals_closed, linewidth=line_width, color=colour,
                label=gname)
        ax.fill(angles, vals_closed, alpha=fill_alpha, color=colour)

        if show_values:
            for angle, val in zip(angles[:-1], vals):
                ax.text(angle, val, f' {val:{value_fmt}}', fontsize=VALUE_FONTSIZE,
                        ha='center', va='bottom')

    if ylim is not None:
        ax.set_ylim(ylim)

    ax.tick_params(axis='y', labelsize=TICK_FONTSIZE - 1)

    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight=TITLE_FONTWEIGHT,
                      y=1.08)

    ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1),
              fontsize=LEGEND_FONTSIZE, frameon=False)

    return fig, ax


# ============================= DEMO DATA ====================================


def _demo_data():
    """Generate fake data: 4 methods, 5 metrics."""
    np.random.seed(123)
    categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Speed']
    groups = {
        'Ours':       np.round(np.random.uniform(0.80, 0.96, 5), 2).tolist(),
        'Baseline A': np.round(np.random.uniform(0.70, 0.90, 5), 2).tolist(),
        'Baseline B': np.round(np.random.uniform(0.65, 0.88, 5), 2).tolist(),
        'Baseline C': np.round(np.random.uniform(0.60, 0.85, 5), 2).tolist(),
    }
    return categories, groups


# ============================= MAIN =========================================

if __name__ == '__main__':
    categories, groups = _demo_data()

    fig, ax = plot_radar(categories, groups,
                         title='Multi-Dimensional Method Comparison',
                         palette='cool4', show_values=True)
    fig.tight_layout()
    out_path = r'E:\ccsx\files\process\radar_demo.png'
    fig.savefig(out_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out_path}')
