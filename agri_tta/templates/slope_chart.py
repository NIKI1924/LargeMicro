"""
Template — Slope Chart
========================
Compares values at two time points (before / after) for multiple groups.
Each group is a line connecting its two values, making it easy to spot
who improved, declined, or stayed flat.

Applicable scenarios:
  - Pre / post intervention comparison
  - Year-over-year ranking changes
  - Treatment effect visualisation

Features:
  - Lines coloured by direction (up / down / flat)
  - Left and right value labels
  - Configurable time-point labels
  - Semi-open axes, 6 built-in palettes

Usage:
  1. Prepare names, left_values, right_values.
  2. Call plot_slope(ax, names, left, right, ...).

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

def plot_slope(ax, names, left_values, right_values,
               left_label='Before', right_label='After',
               title=None, palette='cool4', linewidth=2.0,
               marker_size=80, show_values=True, value_fmt='.2f',
               color_up=None, color_down=None, color_flat=None):
    """
    Draw a slope chart on *ax*.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    names : list of str
    left_values, right_values : array-like  Values at two time points.
    left_label, right_label : str           Column headers.
    color_up, color_down, color_flat : str   Override directional colours.
    """
    pal = PALETTES.get(palette, PALETTES['cool4']) if isinstance(palette, str) else palette
    c_up   = color_up   or pal[1 % len(pal)]
    c_down = color_down or pal[3 % len(pal)]
    c_flat = color_flat or '#999999'

    names = list(names)
    lv = np.asarray(left_values, dtype=float)
    rv = np.asarray(right_values, dtype=float)

    x_left, x_right = 0.0, 1.0

    for i in range(len(names)):
        diff = rv[i] - lv[i]
        if diff > 0.001:
            c = c_up
        elif diff < -0.001:
            c = c_down
        else:
            c = c_flat

        ax.plot([x_left, x_right], [lv[i], rv[i]],
                color=c, linewidth=linewidth, zorder=1)
        ax.scatter([x_left, x_right], [lv[i], rv[i]],
                   s=marker_size, color=c, edgecolors='white',
                   linewidths=0.6, zorder=2)

        # Labels
        if show_values:
            ax.text(x_left - 0.05, lv[i],
                    f'{names[i]}  {lv[i]:{value_fmt}}',
                    ha='right', va='center', fontsize=TICK_FONTSIZE, color=c)
            ax.text(x_right + 0.05, rv[i],
                    f'{rv[i]:{value_fmt}}  {names[i]}',
                    ha='left', va='center', fontsize=TICK_FONTSIZE, color=c)

    # Column headers
    y_max = max(lv.max(), rv.max())
    y_min = min(lv.min(), rv.min())
    margin = (y_max - y_min) * 0.08
    ax.text(x_left, y_max + margin, left_label, ha='center', va='bottom',
            fontsize=LABEL_FONTSIZE, fontweight='bold')
    ax.text(x_right, y_max + margin, right_label, ha='center', va='bottom',
            fontsize=LABEL_FONTSIZE, fontweight='bold')

    ax.set_xlim(-0.4, 1.4)
    ax.set_ylim(y_min - margin, y_max + margin * 2.5)
    ax.axis('off')

    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight='bold', pad=15)
    return ax

# ============================= DEMO DATA ====================================

def _demo_data():
    """Model metrics before and after fine-tuning."""
    names = ['Model A', 'Model B', 'Model C', 'Model D', 'Model E', 'Model F']
    left   = [0.78, 0.82, 0.75, 0.88, 0.70, 0.85]
    right  = [0.85, 0.80, 0.83, 0.91, 0.79, 0.86]
    return names, left, right

# ============================= MAIN =========================================

if __name__ == '__main__':
    names, left, right = _demo_data()
    fig, ax = plt.subplots(figsize=(8, 7))
    plot_slope(ax, names, left, right,
               left_label='Before Tuning', right_label='After Tuning',
               title='Fine-Tuning Impact — Slope Chart', palette='cool4')
    fig.tight_layout()
    out = r'E:\ccsx\files\process\slope_chart_demo.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved -> {out}')
