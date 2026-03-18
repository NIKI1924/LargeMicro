"""
=============================================================================
 Template: Grouped Boxplot
=============================================================================
 Draws a grouped boxplot (multiple hue groups per x-category) with an
 optional stripplot (jitter) overlay for individual data points.

 Features:
   - seaborn.boxplot with hue for side-by-side group comparison
   - Optional seaborn.stripplot overlay (dodge-aligned)
   - Semi-open axes (top + right spines removed)
   - 6 built-in palettes, auto-sliced to match number of hue levels

 Usage:
   1. Pass a long-form DataFrame with x, y, and hue columns to
      plot_grouped_boxplot().
   2. Run this file directly for a demo (3 x-categories, 2 hue groups,
      25 samples each).

 Dependencies: numpy, pandas, seaborn, matplotlib
=============================================================================
"""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ============================= GLOBAL STYLE =================================

plt.rcParams.update({
    'font.family': 'Liberation Serif',
    'axes.linewidth': 1.2,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
})

# ============================= STYLE CONSTANTS ==============================

TITLE_FONTSIZE  = 14
LABEL_FONTSIZE  = 12
TICK_FONTSIZE   = 11
LEGEND_FONTSIZE = 11
DPI             = 300

# ============================= PALETTES =====================================

PALETTES = {
    'coolwarm6': ['#4575b4', '#91bfdb', '#e0f3f8', '#fee090', '#fc8d59', '#d73027'],
    'viridis5':  ['#440154', '#3b528b', '#21918c', '#5ec962', '#fde725'],
    'cool4':     ['#4E79A7', '#59A14F', '#F28E2B', '#E15759'],
    'nature4':   ['#8ECFC9', '#FFBE7A', '#FA7F6F', '#82B0D2'],
    'bright3':   ['#66C2A5', '#FC8D62', '#8DA0CB'],
    'paired6':   ['#A6CEE3', '#1F78B4', '#B2DF8A', '#33A02C', '#FB9A99', '#E31A1C'],
}

# ============================= HELPERS ======================================

def _resolve_palette(palette, n=None):
    """
    Return a list of hex colours.  If *palette* is a PALETTES key, look it up;
    if it is already a list, return it directly.  *n* trims to first n colours
    if provided.
    """
    if isinstance(palette, list):
        colors = palette
    else:
        colors = PALETTES.get(palette, PALETTES['nature4'])
    if n is not None:
        colors = colors[:n]
    return colors

# ============================= CORE FUNCTION ================================

def plot_grouped_boxplot(ax, data, x, y, hue, title=None, palette='nature4',
                         show_points=False, point_alpha=0.5, point_size=3,
                         width=0.7):
    """
    Draw a grouped boxplot on the given Axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    data : pd.DataFrame
        Long-form data.
    x : str
        Column name for the x-axis categories.
    y : str
        Column name for the continuous variable.
    hue : str
        Column name for the grouping (hue) variable.
    title : str, optional
        Axes title.
    palette : str or list
        Palette name from PALETTES or list of hex colours.
    show_points : bool
        Overlay individual data points (stripplot).
    point_alpha : float
        Opacity for strip-plot points (0-1).
    point_size : float
        Marker size for strip-plot points.
    width : float
        Total width allocated per x-category for all hue boxes.

    Returns
    -------
    matplotlib.axes.Axes
    """
    n_hue = data[hue].nunique()
    colors = _resolve_palette(palette, n_hue)

    # Boxplot layer
    sns.boxplot(
        data=data, x=x, y=y, hue=hue, ax=ax,
        palette=colors,
        width=width,
        linewidth=1.2,
        boxprops=dict(edgecolor='black', linewidth=1.2),
        medianprops=dict(color='black', linewidth=1.5),
        whiskerprops=dict(color='black', linewidth=1.0),
        capprops=dict(color='black', linewidth=1.0),
        flierprops=dict(marker='o', markersize=3, markerfacecolor='grey',
                        markeredgecolor='grey', alpha=0.4),
    )

    # Optional stripplot overlay
    if show_points:
        sns.stripplot(
            data=data, x=x, y=y, hue=hue, ax=ax,
            palette=colors,
            dodge=True,
            alpha=point_alpha,
            size=point_size,
            edgecolor='none',
            jitter=True,
            legend=False,
        )

    # --- Semi-open axes ---
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Labels
    ax.set_xlabel(x, fontsize=LABEL_FONTSIZE)
    ax.set_ylabel(y, fontsize=LABEL_FONTSIZE)
    ax.tick_params(axis='both', labelsize=TICK_FONTSIZE)

    # Legend
    handles, labels_leg = ax.get_legend_handles_labels()
    # sns.boxplot may double-add labels when stripplot also has hue; deduplicate
    seen = set()
    unique_handles, unique_labels = [], []
    for h, l in zip(handles, labels_leg):
        if l not in seen:
            seen.add(l)
            unique_handles.append(h)
            unique_labels.append(l)
    ax.legend(unique_handles, unique_labels,
              fontsize=LEGEND_FONTSIZE, frameon=False,
              title=hue, title_fontsize=LEGEND_FONTSIZE)

    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight='bold', pad=10)

    return ax


# ============================= DEMO DATA ====================================

def _demo_data():
    """
    Generate a DataFrame with 3 x-categories, 2 hue groups, 25 samples each.
    """
    np.random.seed(99)

    x_cats = ['Region A', 'Region B', 'Region C']
    hue_groups = ['Male', 'Female']

    frames = []
    base_means = {'Region A': 50, 'Region B': 60, 'Region C': 55}
    hue_shift  = {'Male': 0, 'Female': 5}

    for xc in x_cats:
        for hg in hue_groups:
            mu = base_means[xc] + hue_shift[hg]
            frames.append(pd.DataFrame({
                'Region': xc,
                'Sex': hg,
                'Score': np.random.normal(mu, 8, 25),
            }))

    return pd.concat(frames, ignore_index=True)


# ============================= MAIN =========================================

if __name__ == '__main__':
    import os

    out_dir = r'E:\ccsx\files\process'
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'grouped_boxplot_demo.png')

    data = _demo_data()

    fig, ax = plt.subplots(figsize=(9, 6))
    plot_grouped_boxplot(
        ax, data, x='Region', y='Score', hue='Sex',
        title='Score by Region and Sex',
        palette='nature4',
        show_points=True,
        point_alpha=0.5,
        point_size=3,
        width=0.7,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches='tight')
    print(f'[grouped_boxplot] saved → {out_path}')
    plt.show()
