"""
Template — Waterfall Chart
============================
Shows cumulative effect of sequential positive / negative values,
revealing how an initial value transforms into a final value.

Applicable scenarios:
  - SHAP / feature contribution breakdown
  - Financial P&L waterfall
  - Sequential process gains and losses

Features:
  - Automatic colouring (positive / negative / total)
  - Connector lines between bars
  - Optional value annotations
  - Horizontal or vertical orientation

Usage:
  1. Prepare names and values (signed deltas).
  2. Call plot_waterfall(ax, names, values, ...).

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

def plot_waterfall(ax, names, values, title=None, palette='nature4',
                   show_total=True, total_label='Total',
                   show_values=True, value_fmt='.1f',
                   show_connectors=True, bar_width=0.6,
                   pos_color=None, neg_color=None, total_color=None):
    """
    Draw a waterfall chart on *ax*.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    names : list of str        Step labels.
    values : array-like        Signed deltas for each step.
    show_total : bool          Append a total bar.
    total_label : str
    show_values : bool         Annotate bar values.
    show_connectors : bool     Draw thin lines connecting consecutive bars.
    pos_color, neg_color, total_color : str or None  Override colours.
    """
    pal = PALETTES.get(palette, PALETTES['nature4']) if isinstance(palette, str) else palette
    pc = pos_color or pal[0]
    nc = neg_color or pal[2 % len(pal)]
    tc = total_color or pal[3 % len(pal)]

    names = list(names)
    values = np.asarray(values, dtype=float)
    cumulative = np.cumsum(values)
    bottoms = np.concatenate([[0], cumulative[:-1]])

    if show_total:
        names.append(total_label)
        values = np.append(values, cumulative[-1])
        bottoms = np.append(bottoms, 0)
        cumulative = np.append(cumulative, cumulative[-1])

    n = len(names)
    x = np.arange(n)
    colors = []
    for i in range(n):
        if show_total and i == n - 1:
            colors.append(tc)
        elif values[i] >= 0:
            colors.append(pc)
        else:
            colors.append(nc)

    # Draw bars
    bar_bottoms = np.where(values >= 0, bottoms, bottoms + values)
    bar_heights = np.abs(values)
    ax.bar(x, bar_heights, bottom=bar_bottoms, width=bar_width,
           color=colors, edgecolor='white', linewidth=0.5, zorder=2)

    # Connectors
    if show_connectors:
        for i in range(n - 1):
            if show_total and i == n - 2:
                continue
            y_conn = cumulative[i]
            ax.hlines(y_conn, x[i] + bar_width / 2, x[i + 1] - bar_width / 2,
                      color='grey', linewidth=0.8, linestyle='-', zorder=1)

    # Value labels
    if show_values:
        for i in range(n):
            y_text = bar_bottoms[i] + bar_heights[i]
            offset = bar_heights.max() * 0.02
            sign = '+' if values[i] > 0 and not (show_total and i == n - 1) else ''
            ax.text(x[i], y_text + offset,
                    f'{sign}{values[i]:{value_fmt}}',
                    ha='center', va='bottom', fontsize=VALUE_FONTSIZE)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=TICK_FONTSIZE, rotation=30, ha='right')
    ax.tick_params(axis='y', labelsize=TICK_FONTSIZE)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight='bold', pad=10)
    return ax

# ============================= DEMO DATA ====================================

def _demo_data():
    """SHAP-style feature contribution breakdown."""
    names = ['Base Value', 'Age', 'BMI', 'Blood Pressure',
             'Glucose', 'Smoking', 'Exercise', 'Medication']
    values = [50.0, 8.5, -3.2, 5.1, -7.8, -4.3, 6.0, 2.5]
    return names, values

# ============================= MAIN =========================================

if __name__ == '__main__':
    names, values = _demo_data()
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_waterfall(ax, names, values,
                   title='Risk Score Breakdown — Waterfall',
                   palette='nature4')
    fig.tight_layout()
    out = r'E:\ccsx\files\process\waterfall_demo.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved -> {out}')
