"""
Template — Forest Plot
=======================
Forest plot / dot plot with confidence intervals for displaying
point estimates and uncertainty across multiple methods or studies.

Applicable scenarios:
  - Meta-analysis effect sizes with confidence intervals
  - Model performance comparison (AUC, accuracy) with CIs
  - Odds ratios / hazard ratios across subgroups
  - Any ranked point-estimate + uncertainty display

Features:
  - Horizontal layout with scatter points and error bars
  - Best value highlighted with diamond marker
  - Optional reference line (e.g. null effect, baseline)
  - Sort by value for easy ranking
  - Semi-open axes (top & right spines hidden)
  - 6 built-in colour palettes

Usage:
  1. Prepare names, values, and optionally ci_low/ci_high or errors
  2. Call plot_forest(ax, names, values, ...)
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


def plot_forest(ax, names, values, ci_low=None, ci_high=None, errors=None,
                title=None, xlabel=None, palette='cool4', marker_size=80,
                highlight_best=True, reference_line=None, sort_by_value=True):
    """
    Draw a forest plot on the given Axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    names : list
        Method / study names (one per row).
    values : list or array
        Point estimates.
    ci_low, ci_high : list or array, optional
        Lower and upper confidence-interval bounds.  If not given, *errors*
        is used to compute symmetric CIs.
    errors : list or array, optional
        Symmetric error bars (used if ci_low / ci_high not provided).
    title : str, optional
        Axes title.
    xlabel : str, optional
        X-axis label.
    palette : str or list
        Key into PALETTES or a list of colours.
    marker_size : float
        Scatter marker area (s parameter).
    highlight_best : bool
        If True, the best (maximum) value is drawn with a diamond marker
        and the first palette colour; other points use the second colour.
    reference_line : float, optional
        Draws a dashed vertical reference line at this x-value.
    sort_by_value : bool
        Whether to sort rows by value ascending (largest at top).
    """
    colours = PALETTES.get(palette, palette) if isinstance(palette, str) else palette
    names = list(names)
    values = np.asarray(values, dtype=float)

    # Compute error bounds
    if ci_low is not None and ci_high is not None:
        ci_low = np.asarray(ci_low, dtype=float)
        ci_high = np.asarray(ci_high, dtype=float)
        xerr_lo = values - ci_low
        xerr_hi = ci_high - values
    elif errors is not None:
        errs = np.asarray(errors, dtype=float)
        xerr_lo = errs
        xerr_hi = errs
    else:
        xerr_lo = None
        xerr_hi = None

    # Sort
    if sort_by_value:
        order = np.argsort(values)
        values = values[order]
        names = [names[i] for i in order]
        if xerr_lo is not None:
            xerr_lo = xerr_lo[order]
            xerr_hi = xerr_hi[order]

    y_pos = np.arange(len(names))
    best_idx = np.argmax(values) if highlight_best else -1

    # Reference line
    if reference_line is not None:
        ax.axvline(reference_line, color='grey', linestyle='--', linewidth=0.8,
                   zorder=0)

    # Plot each point
    for i in range(len(names)):
        is_best = (i == best_idx)
        colour = colours[0] if is_best else colours[1 % len(colours)]
        marker = 'D' if is_best else 'o'
        ms = marker_size * 1.3 if is_best else marker_size
        zord = 5 if is_best else 3

        if xerr_lo is not None:
            ax.errorbar(values[i], y_pos[i],
                        xerr=[[xerr_lo[i]], [xerr_hi[i]]],
                        fmt='none', ecolor=colour, elinewidth=1.2,
                        capsize=4, capthick=1.0, zorder=zord - 1)

        ax.scatter(values[i], y_pos[i], s=ms, marker=marker,
                   color=colour, edgecolors='white', linewidths=0.5,
                   zorder=zord)

    # Y-axis labels
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=TICK_FONTSIZE)
    ax.tick_params(axis='x', labelsize=TICK_FONTSIZE)

    # Invert y so largest value is at top
    ax.invert_yaxis()

    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight=TITLE_FONTWEIGHT,
                      pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=LABEL_FONTSIZE)

    # Semi-open axes
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    return ax


# ============================= DEMO DATA ====================================


def _demo_data():
    """Generate fake data: 8 methods with AUC point estimates and CIs."""
    np.random.seed(2024)
    names = [f'Model {chr(65 + i)}' for i in range(8)]
    values = np.round(np.random.uniform(0.78, 0.95, 8), 3)
    half_widths = np.round(np.random.uniform(0.01, 0.04, 8), 3)
    ci_low = np.round(values - half_widths, 3)
    ci_high = np.round(values + half_widths, 3)
    return names, values, ci_low, ci_high


# ============================= MAIN =========================================

if __name__ == '__main__':
    names, values, ci_low, ci_high = _demo_data()

    fig, ax = plt.subplots(figsize=(8, 6))
    plot_forest(ax, names, values, ci_low=ci_low, ci_high=ci_high,
                title='Model Performance (AUC)', xlabel='AUC',
                palette='cool4', reference_line=0.85)
    fig.tight_layout()
    out_path = r'E:\ccsx\files\process\forest_plot_demo.png'
    fig.savefig(out_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out_path}')
