"""
Template — Line Comparison Chart
==================================
Line chart for comparing training curves, convergence trends,
or time-series across multiple methods.

Applicable scenarios:
  - Training / validation loss over epochs
  - Convergence comparison across optimisers
  - Year-over-year trend comparison
  - Any multi-series line plot with optional confidence bands

Features:
  - Auto-cycled distinct markers for each series
  - fill_between confidence / error bands
  - Optional grid lines
  - Semi-open axes (top & right spines hidden)
  - 6 built-in colour palettes

Usage:
  1. Prepare x (shared x-axis), groups dict {'method': [y_values]},
     and optionally errors dict {'method': [err_values]}
  2. Call plot_line_comparison(ax, x, groups, ...)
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
DPI              = 300

MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']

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


def plot_line_comparison(ax, x, groups, errors=None, title=None,
                         xlabel=None, ylabel=None, palette='cool4',
                         line_width=2.0, marker='o', marker_size=6,
                         fill_between=True, fill_alpha=0.15, show_grid=True):
    """
    Draw a multi-series line comparison chart on the given Axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    x : array-like
        Shared x-axis data (e.g. epochs, years).
    groups : dict
        {'method_name': [y_values]}.
    errors : dict, optional
        {'method_name': [error_values]} for confidence / error bands.
    title : str, optional
        Axes title.
    xlabel, ylabel : str, optional
        Axis labels.
    palette : str or list
        Key into PALETTES or a list of colours.
    line_width : float
        Line width for each series.
    marker : str or None
        If a single string, auto-cycle through MARKERS instead.
        Set to None to disable markers.
    marker_size : float
        Marker size (markersize parameter).
    fill_between : bool
        Whether to draw shaded error bands when errors are provided.
    fill_alpha : float
        Alpha for the error band fill.
    show_grid : bool
        Whether to show light grid lines.
    """
    colours = PALETTES.get(palette, palette) if isinstance(palette, str) else palette
    x = np.asarray(x)

    for i, (gname, yvals) in enumerate(groups.items()):
        y = np.asarray(yvals, dtype=float)
        colour = colours[i % len(colours)]
        mk = MARKERS[i % len(MARKERS)] if marker else None

        ax.plot(x, y, color=colour, linewidth=line_width,
                marker=mk, markersize=marker_size,
                markeredgecolor='white', markeredgewidth=0.5,
                label=gname, zorder=3)

        if fill_between and errors and gname in errors:
            err = np.asarray(errors[gname], dtype=float)
            ax.fill_between(x, y - err, y + err, color=colour,
                            alpha=fill_alpha, zorder=1)

    # Grid
    if show_grid:
        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.5, zorder=0)

    ax.tick_params(axis='both', labelsize=TICK_FONTSIZE)

    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight=TITLE_FONTWEIGHT,
                      pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=LABEL_FONTSIZE)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=LABEL_FONTSIZE)

    # Semi-open axes
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.legend(fontsize=LEGEND_FONTSIZE, frameon=False)

    return ax


# ============================= DEMO DATA ====================================


def _demo_data():
    """Generate fake training curves: 4 methods over 10 epochs."""
    np.random.seed(7)
    x = np.arange(1, 11)
    groups = {}
    errors = {}
    for name, base, slope in [('Ours', 0.60, 0.035),
                               ('Baseline A', 0.55, 0.030),
                               ('Baseline B', 0.50, 0.028),
                               ('Baseline C', 0.48, 0.025)]:
        noise = np.random.normal(0, 0.008, len(x))
        y = base + slope * np.log1p(x) + noise
        groups[name] = np.round(y, 4).tolist()
        errors[name] = np.round(np.random.uniform(0.01, 0.03, len(x)), 4).tolist()
    return x, groups, errors


# ============================= MAIN =========================================

if __name__ == '__main__':
    x, groups, errors = _demo_data()

    fig, ax = plt.subplots(figsize=(9, 6))
    plot_line_comparison(ax, x, groups, errors=errors,
                         title='Training Curve Comparison',
                         xlabel='Epoch', ylabel='Validation AUC',
                         palette='cool4')
    fig.tight_layout()
    out_path = r'E:\ccsx\files\process\line_comparison_demo.png'
    fig.savefig(out_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out_path}')
