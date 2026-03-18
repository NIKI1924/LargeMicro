"""
=============================================================================
 Template: Clustermap with Dendrogram
=============================================================================
 Produces a publication-ready clustermap (seaborn.clustermap) with:
   - Hierarchical clustering dendrograms on rows and/or columns
   - Optional row_colors / col_colors annotation bars
   - Custom colourmap built from PALETTES
   - Configurable linkage method & distance metric

 Usage:
   1. Pass a numeric DataFrame or 2-D array to plot_clustermap().
   2. Run this file directly for a demo (20x10 random matrix, 3-group
      row_colors).

 Dependencies: numpy, pandas, seaborn, matplotlib, scipy
=============================================================================
"""

import numpy as np
import pandas as pd
import seaborn as sns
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

TITLE_FONTSIZE  = 14
LABEL_FONTSIZE  = 12
TICK_FONTSIZE   = 11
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

def _build_cmap(name):
    """
    If *name* is a key in PALETTES, build a LinearSegmentedColormap.
    Otherwise assume it is a valid matplotlib colourmap name and return as-is.
    """
    if name in PALETTES:
        colors = PALETTES[name]
        return LinearSegmentedColormap.from_list(name, colors, N=256)
    return name

# ============================= CORE FUNCTION ================================

def plot_clustermap(data, row_colors=None, col_colors=None, title=None,
                    cmap='coolwarm6', metric='correlation', method='single',
                    standard_scale=1, figsize=(10, 8), annot=False,
                    cbar_pos=(0.02, 0.8, 0.03, 0.15)):
    """
    Draw a hierarchically-clustered heatmap with dendrograms.

    Parameters
    ----------
    data : pd.DataFrame or 2-D array
        Numeric matrix to cluster and display.
    row_colors : pd.Series / pd.DataFrame / list, optional
        Colour annotations for rows.
    col_colors : pd.Series / pd.DataFrame / list, optional
        Colour annotations for columns.
    title : str, optional
        Figure suptitle.
    cmap : str
        Palette key from PALETTES or a matplotlib colourmap name.
    metric : str
        Distance metric for scipy.spatial.distance.pdist.
    method : str
        Linkage method for scipy.cluster.hierarchy.linkage.
    standard_scale : int or None
        0 = standardise rows, 1 = standardise columns, None = no scaling.
    figsize : tuple
        (width, height) in inches.
    annot : bool
        Whether to annotate cells with numeric values.
    cbar_pos : tuple
        (left, bottom, width, height) for the colour-bar axes.

    Returns
    -------
    seaborn.matrix.ClusterGrid
        Note: clustermap creates its own figure, so no *ax* parameter.
    """
    resolved_cmap = _build_cmap(cmap)

    g = sns.clustermap(
        data,
        row_colors=row_colors,
        col_colors=col_colors,
        cmap=resolved_cmap,
        metric=metric,
        method=method,
        standard_scale=standard_scale,
        figsize=figsize,
        annot=annot,
        fmt='.2f' if annot else '',
        linewidths=0.3,
        linecolor='white',
        dendrogram_ratio=(0.08, 0.06),
        tree_kws=dict(linewidths=0.8, colors='#333333'),
        cbar_pos=cbar_pos,
        cbar_kws=dict(orientation='vertical'),
    )

    # --- style tweaks ---
    g.ax_heatmap.tick_params(axis='both', labelsize=TICK_FONTSIZE)
    g.ax_heatmap.set_xlabel('')
    g.ax_heatmap.set_ylabel('')

    if title:
        g.figure.suptitle(title, fontsize=TITLE_FONTSIZE, fontweight='bold',
                          y=1.02)

    return g


# ============================= DEMO DATA ====================================

def _demo_data():
    """
    Generate a 20-row x 10-column random matrix with row_colors for 3 groups.
    """
    np.random.seed(42)

    n_rows, n_cols = 20, 10
    data = pd.DataFrame(
        np.random.randn(n_rows, n_cols),
        index=[f'Gene_{i+1}' for i in range(n_rows)],
        columns=[f'Sample_{j+1}' for j in range(n_cols)],
    )

    # Add some structure: first 7 genes elevated in first 4 samples
    data.iloc[:7, :4] += 2.5

    # Row colour annotation — 3 groups
    group_labels = (['Group A'] * 7 + ['Group B'] * 7 + ['Group C'] * 6)
    group_palette = {'Group A': '#8ECFC9', 'Group B': '#FFBE7A', 'Group C': '#FA7F6F'}
    row_colors = pd.Series(group_labels, index=data.index, name='Group').map(group_palette)

    return data, row_colors


# ============================= MAIN =========================================

if __name__ == '__main__':
    import os

    out_dir = r'E:\ccsx\files\process'
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'clustermap_demo.png')

    data, row_colors = _demo_data()
    g = plot_clustermap(
        data,
        row_colors=row_colors,
        title='Clustermap — Demo (20 genes x 10 samples)',
        cmap='coolwarm6',
        metric='euclidean',
        method='ward',
        standard_scale=0,
        annot=False,
    )

    g.savefig(out_path, dpi=DPI, bbox_inches='tight')
    print(f'[clustermap] saved → {out_path}')
    plt.show()
