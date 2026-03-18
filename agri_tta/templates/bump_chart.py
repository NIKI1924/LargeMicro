"""
Template — Bump Chart
======================
Bump chart showing ranking changes across categories / metrics.

Applicable scenarios:
  - Tracking how methods rank across multiple evaluation criteria
  - Year-over-year ranking shifts
  - Competition placement visualization
  - Any rank-trajectory display

Features:
  - Line + scatter for each method with distinct colours
  - Inverted y-axis (rank 1 at top)
  - Right-side method labels for easy reading
  - Horizontal grid lines on rank positions
  - Semi-open axes (top & right spines hidden)
  - 6 built-in colour palettes

Usage:
  1. Prepare categories (x-axis labels) and rankings dict
     {'method': [rank_at_cat1, rank_at_cat2, ...]}  (1 = best)
  2. Call plot_bump_chart(ax, categories, rankings, ...)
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
RLABEL_FONTSIZE  = 10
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


def plot_bump_chart(ax, categories, rankings, title=None, xlabel=None,
                    palette='cool4', line_width=2.5, marker_size=100,
                    show_labels=True):
    """
    Draw a bump chart on the given Axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    categories : list
        X-axis category names (e.g. metric names or time points).
    rankings : dict
        {'method_name': [rank1, rank2, ...]}.
        Rank 1 = best.  Every list must match len(categories).
    title : str, optional
        Axes title.
    xlabel : str, optional
        X-axis label.
    palette : str or list
        Key into PALETTES or a list of colours.
    line_width : float
        Width of the connecting lines.
    marker_size : float
        Scatter marker area (s parameter).
    show_labels : bool
        Whether to place method labels on the right side.
    """
    colours = PALETTES.get(palette, palette) if isinstance(palette, str) else palette
    x = np.arange(len(categories))

    for i, (method, ranks) in enumerate(rankings.items()):
        ranks = np.asarray(ranks, dtype=float)
        colour = colours[i % len(colours)]

        ax.plot(x, ranks, color=colour, linewidth=line_width,
                zorder=2, solid_capstyle='round')
        ax.scatter(x, ranks, s=marker_size, color=colour,
                   edgecolors='white', linewidths=1.0, zorder=3)

        # Right-side label
        if show_labels:
            ax.text(x[-1] + 0.15, ranks[-1], method,
                    fontsize=RLABEL_FONTSIZE, va='center', ha='left',
                    color=colour, fontweight='bold')

    # X-axis
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=TICK_FONTSIZE)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=LABEL_FONTSIZE)

    # Y-axis — integer ranks, inverted (1 at top)
    all_ranks = [r for ranks in rankings.values() for r in ranks]
    max_rank = int(max(all_ranks))
    ax.set_yticks(range(1, max_rank + 1))
    ax.set_yticklabels(range(1, max_rank + 1), fontsize=TICK_FONTSIZE)
    ax.invert_yaxis()
    ax.set_ylabel('Rank', fontsize=LABEL_FONTSIZE)

    # Grid on y-axis only
    ax.yaxis.grid(True, linestyle='--', linewidth=0.5, alpha=0.5, zorder=0)
    ax.xaxis.grid(False)

    # Extend x-axis a bit for right-side labels
    if show_labels:
        ax.set_xlim(-0.3, x[-1] + 1.2)
    else:
        ax.set_xlim(-0.3, x[-1] + 0.3)

    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight=TITLE_FONTWEIGHT,
                      pad=10)

    # Semi-open axes
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    return ax


# ============================= DEMO DATA ====================================


def _demo_data():
    """Generate fake rankings: 5 methods across 4 metrics."""
    categories = ['AUC', 'F1-Score', 'Precision', 'Recall']
    rankings = {
        'Ours':       [1, 2, 1, 1],
        'Baseline A': [2, 1, 3, 2],
        'Baseline B': [3, 3, 2, 4],
        'Baseline C': [4, 5, 4, 3],
        'Baseline D': [5, 4, 5, 5],
    }
    return categories, rankings


# ============================= MAIN =========================================

if __name__ == '__main__':
    categories, rankings = _demo_data()

    fig, ax = plt.subplots(figsize=(9, 6))
    plot_bump_chart(ax, categories, rankings,
                    title='Ranking Changes Across Metrics',
                    palette='cool4')
    fig.tight_layout()
    out_path = r'E:\ccsx\files\process\bump_chart_demo.png'
    fig.savefig(out_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out_path}')
