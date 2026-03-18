"""
Template -- Annotated Time Series
==================================
Single time-series line plot with optional fill_between shading
and event annotations connected by arrows.

Applicable scenarios:
  - Clinical endpoint over time with key events marked
  - Stock / economic indicator with crash / recovery labels
  - Environmental measurement with threshold exceedance annotations
  - Any continuous signal where specific events deserve callouts

Each chart contains:
  - Line plot (with optional fill to x-axis or confidence band)
  - Arrow-connected text annotations for key events
  - Semi-open axes (top + right spines hidden)

Usage:
  1. Prepare x, y arrays and an annotations list of dicts.
  2. Call plot_annotated_timeseries(ax, x, y, annotations, ...).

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

TITLE_FONTSIZE      = 14
LABEL_FONTSIZE      = 12
TICK_FONTSIZE       = 11
ANNOTATION_FONTSIZE = 10
LINE_WIDTH          = 2.0
FILL_ALPHA          = 0.15

# ============================= COLOR PALETTES ===============================

PALETTES = {
    'coolwarm6': ['#4575b4', '#91bfdb', '#e0f3f8', '#fee090', '#fc8d59', '#d73027'],
    'viridis5':  ['#440154', '#3b528b', '#21918c', '#5ec962', '#fde725'],
    'cool4':     ['#4E79A7', '#59A14F', '#F28E2B', '#E15759'],
    'nature4':   ['#8ECFC9', '#FFBE7A', '#FA7F6F', '#82B0D2'],
    'bright3':   ['#66C2A5', '#FC8D62', '#8DA0CB'],
    'paired6':   ['#A6CEE3', '#1F78B4', '#B2DF8A', '#33A02C', '#FB9A99', '#E31A1C'],
}

# ============================= CORE FUNCTION ================================


def plot_annotated_timeseries(ax, x, y, annotations=None, title=None,
                              xlabel=None, ylabel=None, palette='cool4',
                              fill=True, line_color_idx=0,
                              fill_color_idx=0, linewidth=None,
                              fill_alpha=None, y_lower=None):
    """
    Draw a time-series line with optional fill and event annotations.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    x : array-like
        Time / x-axis values.
    y : array-like
        Signal values.
    annotations : list of dict or None
        Each dict may contain:
            x      : x-coordinate of the event point
            y      : y-coordinate of the event point
            text   : label string
            arrow  : bool, whether to draw an arrow (default True)
            text_x : x-position for the text (if arrow=True)
            text_y : y-position for the text (if arrow=True)
            color  : override colour for this annotation
    title : str or None
    xlabel, ylabel : str or None
    palette : str
        Key in PALETTES.
    fill : bool
        Fill between y and 0 (or y_lower).
    line_color_idx : int
        Index into the palette for the line colour.
    fill_color_idx : int
        Index into the palette for the fill colour (defaults to same as line).
    linewidth : float or None
        Override LINE_WIDTH.
    fill_alpha : float or None
        Override FILL_ALPHA.
    y_lower : array-like or None
        Lower bound for fill_between (defaults to 0).
    """
    pal = PALETTES.get(palette, PALETTES['cool4'])
    lc = pal[line_color_idx % len(pal)]
    fc = pal[fill_color_idx % len(pal)]
    lw = linewidth or LINE_WIDTH
    fa = fill_alpha or FILL_ALPHA

    ax.plot(x, y, color=lc, linewidth=lw, zorder=3)

    if fill:
        lower = y_lower if y_lower is not None else 0
        ax.fill_between(x, lower, y, color=fc, alpha=fa, zorder=2)

    # Annotations
    if annotations:
        for ann in annotations:
            ax_x = ann['x']
            ax_y = ann['y']
            text = ann.get('text', '')
            use_arrow = ann.get('arrow', True)
            ann_color = ann.get('color', pal[1 % len(pal)])

            if use_arrow:
                tx = ann.get('text_x', ax_x)
                ty = ann.get('text_y', ax_y + (np.ptp(y) * 0.15))
                ax.annotate(
                    text,
                    xy=(ax_x, ax_y),
                    xytext=(tx, ty),
                    fontsize=ANNOTATION_FONTSIZE,
                    color=ann_color,
                    fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color=ann_color, lw=1.5),
                    ha='center', va='bottom',
                    zorder=5,
                )
            else:
                ax.text(ax_x, ax_y, text,
                        fontsize=ANNOTATION_FONTSIZE,
                        color=ann_color, fontweight='bold',
                        ha='center', va='bottom', zorder=5)

            # Dot at event location
            ax.scatter([ax_x], [ax_y], color=ann_color, s=40, zorder=6,
                       edgecolors='white', linewidths=0.8)

    # Semi-open axes
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.tick_params(axis='both', labelsize=TICK_FONTSIZE)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=LABEL_FONTSIZE)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=LABEL_FONTSIZE)
    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE, pad=10)


# ============================= DEMO DATA ====================================


def _demo_data():
    """Generate a sine-like curve with 3 annotated events."""
    rng = np.random.default_rng(12)
    x = np.linspace(0, 4 * np.pi, 200)
    y = np.sin(x) * (1 + 0.3 * x) + rng.normal(0, 0.15, len(x))

    annotations = [
        {'x': np.pi * 0.5, 'y': 1.15,
         'text': 'Peak A', 'arrow': True,
         'text_x': np.pi * 0.5 + 0.8, 'text_y': 2.5},
        {'x': np.pi * 2.0, 'y': -1.8,
         'text': 'Trough B', 'arrow': True,
         'text_x': np.pi * 2.0 - 1.0, 'text_y': -3.5},
        {'x': np.pi * 3.5, 'y': 2.0,
         'text': 'Recovery C', 'arrow': True,
         'text_x': np.pi * 3.5 + 1.0, 'text_y': 4.0},
    ]
    return x, y, annotations


# ============================= MAIN =========================================

if __name__ == '__main__':
    x, y, annotations = _demo_data()

    fig, ax = plt.subplots(figsize=(10, 5))
    plot_annotated_timeseries(ax, x, y, annotations=annotations,
                              title='Annotated Signal Over Time',
                              xlabel='Time (radians)', ylabel='Amplitude',
                              palette='cool4', fill=True)

    fig.tight_layout()
    out = r'E:\ccsx\files\process\annotated_timeseries_demo.png'
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved  {out}')
