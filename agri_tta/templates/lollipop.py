"""
Template — Lollipop Chart
===========================
Horizontal dots connected to a baseline by thin stems.
A cleaner, modern alternative to bar charts for ranked values.

Applicable scenarios:
  - Feature importance ranking
  - Model metric comparison
  - Score / rating display

Features:
  - Horizontal or vertical orientation
  - Optional value annotations
  - Gradient colouring by value
  - Baseline reference line
  - Semi-open axes, 6 built-in palettes

Usage:
  1. Prepare names and values arrays.
  2. Call plot_lollipop(ax, names, values, ...).

Dependencies: numpy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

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

def plot_lollipop(ax, names, values, title=None, xlabel=None,
                  palette='cool4', sort=True, ascending=True,
                  horizontal=True, show_values=True, value_fmt='.3f',
                  marker_size=80, stem_linewidth=1.5, baseline=None,
                  color_by_value=False):
    """
    Draw a lollipop chart on *ax*.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    names : list of str
    values : array-like
    sort : bool          Sort by value.
    ascending : bool     Sort direction.
    horizontal : bool    Horizontal (True) or vertical (False).
    show_values : bool   Annotate each dot with its value.
    color_by_value : bool   Use a gradient instead of a single colour.
    baseline : float or None   X-position of stem base (default 0).
    """
    pal = PALETTES.get(palette, PALETTES['cool4']) if isinstance(palette, str) else palette
    names = list(names)
    values = np.asarray(values, dtype=float)
    base = baseline if baseline is not None else 0.0

    if sort:
        order = np.argsort(values)
        if not ascending:
            order = order[::-1]
        values = values[order]
        names = [names[i] for i in order]

    n = len(names)
    y_pos = np.arange(n)

    # Colours
    if color_by_value:
        cmap = LinearSegmentedColormap.from_list('lollipop', pal[:3] if len(pal) >= 3 else pal)
        normed = (values - values.min()) / (values.max() - values.min() + 1e-12)
        colors = [cmap(v) for v in normed]
    else:
        colors = [pal[0]] * n

    if horizontal:
        for i in range(n):
            ax.hlines(y_pos[i], base, values[i], color=colors[i],
                      linewidth=stem_linewidth, zorder=1)
        ax.scatter(values, y_pos, s=marker_size, c=colors,
                   edgecolors='white', linewidths=0.6, zorder=2)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=TICK_FONTSIZE)
        ax.tick_params(axis='x', labelsize=TICK_FONTSIZE)
        if show_values:
            for i, v in enumerate(values):
                ax.text(v + (values.max() - base) * 0.015, y_pos[i],
                        f'{v:{value_fmt}}', va='center', fontsize=VALUE_FONTSIZE)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=LABEL_FONTSIZE)
    else:
        for i in range(n):
            ax.vlines(y_pos[i], base, values[i], color=colors[i],
                      linewidth=stem_linewidth, zorder=1)
        ax.scatter(y_pos, values, s=marker_size, c=colors,
                   edgecolors='white', linewidths=0.6, zorder=2)
        ax.set_xticks(y_pos)
        ax.set_xticklabels(names, fontsize=TICK_FONTSIZE, rotation=45, ha='right')
        ax.tick_params(axis='y', labelsize=TICK_FONTSIZE)
        if show_values:
            for i, v in enumerate(values):
                ax.text(y_pos[i], v + (values.max() - base) * 0.02,
                        f'{v:{value_fmt}}', ha='center', fontsize=VALUE_FONTSIZE)
        if xlabel:
            ax.set_ylabel(xlabel, fontsize=LABEL_FONTSIZE)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight='bold', pad=10)
    return ax

# ============================= DEMO DATA ====================================

def _demo_data():
    """Feature importance scores for 10 features."""
    np.random.seed(99)
    names = [f'Feature {chr(65+i)}' for i in range(10)]
    values = np.round(np.random.uniform(0.02, 0.25, 10), 3)
    return names, values

# ============================= MAIN =========================================

if __name__ == '__main__':
    names, values = _demo_data()
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_lollipop(ax, names, values,
                  title='Feature Importance — Lollipop Chart',
                  xlabel='Importance', palette='cool4',
                  sort=True, color_by_value=True)
    fig.tight_layout()
    out = r'E:\ccsx\files\process\lollipop_demo.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved -> {out}')
