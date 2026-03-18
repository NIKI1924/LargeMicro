"""
Template — Bland-Altman Plot
===============================
Assesses agreement between two measurement methods by plotting the
difference against the mean of paired measurements.

Applicable scenarios:
  - New vs reference measurement method comparison
  - Inter-rater reliability
  - Assay validation

Features:
  - Mean-difference scatter
  - Mean bias line and +/- 1.96 SD limits of agreement
  - Optional confidence intervals for limits
  - Semi-open axes, 6 built-in palettes

Usage:
  1. Prepare two paired measurement arrays (method_a, method_b).
  2. Call plot_bland_altman(ax, method_a, method_b, ...).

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

def plot_bland_altman(ax, method_a, method_b, title=None, palette='cool4',
                      point_size=30, alpha=0.6, show_limits=True,
                      ci_alpha=0.1, xlabel=None, ylabel=None,
                      method_a_name='Method A', method_b_name='Method B'):
    """
    Draw a Bland-Altman plot on *ax*.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    method_a, method_b : array-like   Paired measurements.
    show_limits : bool   Show mean bias and +/- 1.96 SD bands.
    ci_alpha : float     Alpha for limit-of-agreement shading.
    """
    pal = PALETTES.get(palette, PALETTES['cool4']) if isinstance(palette, str) else palette
    a = np.asarray(method_a, dtype=float)
    b = np.asarray(method_b, dtype=float)

    mean_ab = (a + b) / 2
    diff_ab = a - b

    mean_diff = diff_ab.mean()
    sd_diff = diff_ab.std(ddof=1)
    upper = mean_diff + 1.96 * sd_diff
    lower = mean_diff - 1.96 * sd_diff

    ax.scatter(mean_ab, diff_ab, s=point_size, c=pal[0], alpha=alpha,
               edgecolors='white', linewidths=0.3, zorder=2)

    if show_limits:
        x_range = [mean_ab.min(), mean_ab.max()]
        ax.axhline(mean_diff, color=pal[1 % len(pal)], linewidth=1.5,
                   linestyle='-', label=f'Mean = {mean_diff:.2f}')
        ax.axhline(upper, color=pal[2 % len(pal)], linewidth=1.2,
                   linestyle='--', label=f'+1.96 SD = {upper:.2f}')
        ax.axhline(lower, color=pal[2 % len(pal)], linewidth=1.2,
                   linestyle='--', label=f'-1.96 SD = {lower:.2f}')
        ax.axhspan(lower, upper, color=pal[0], alpha=ci_alpha, zorder=0)

    ax.set_xlabel(xlabel or f'Mean of {method_a_name} & {method_b_name}',
                  fontsize=LABEL_FONTSIZE)
    ax.set_ylabel(ylabel or f'{method_a_name} - {method_b_name}',
                  fontsize=LABEL_FONTSIZE)
    ax.tick_params(labelsize=TICK_FONTSIZE)
    ax.legend(fontsize=TICK_FONTSIZE, loc='upper right', frameon=True, framealpha=0.9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight='bold', pad=10)
    return ax

# ============================= DEMO DATA ====================================

def _demo_data():
    """Simulate paired measurements from two devices."""
    rng = np.random.default_rng(42)
    truth = rng.normal(100, 15, 80)
    method_a = truth + rng.normal(2, 5, 80)
    method_b = truth + rng.normal(0, 5, 80)
    return method_a, method_b

# ============================= MAIN =========================================

if __name__ == '__main__':
    a, b = _demo_data()
    fig, ax = plt.subplots(figsize=(9, 6))
    plot_bland_altman(ax, a, b,
                      title='Bland-Altman: Device A vs Device B',
                      palette='cool4')
    fig.tight_layout()
    out = r'E:\ccsx\files\process\bland_altman_demo.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved -> {out}')
