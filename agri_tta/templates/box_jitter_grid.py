"""
Template — Grouped Box-Jitter Grid
===================================
Draws an NxM grid of box plots with overlaid jitter scatter points
and optional p-value brackets.

Applicable scenarios:
  - Multi-group comparison of continuous outcomes (AMD stages, treatment arms …)
  - Biomarker distributions across clinical subgroups
  - Pre/post treatment comparisons with multiple endpoints
  - Any "multi-panel grouped box + scatter + significance brackets" figure

Each subplot contains:
  - Box plot layer (patch_artist, customisable alpha / edge colours)
  - Jitter scatter overlay (dark dots, configurable size & jitter width)
  - Optional stacked p-value bracket annotations
  - Semi-open axes (top & right spines hidden)

Usage:
  1. Build a list[dict], one per subplot.  Required keys:
       panel_name : str, subplot title
       groups     : list[str], group labels (in display order)
       data       : dict  {group_name: 1-D array of values}
     Optional keys:
       y_label       : str, Y-axis label  (default: "")
       p_annotations : list of (g1_idx, g2_idx, text)  p-value brackets
  2. Set NROWS, NCOLS, FIGURE_LABEL, OUT_PATH, GROUP_COLORS in __main__.
  3. Run.

Dependencies: numpy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ============================= GLOBAL STYLE =================================

plt.rcParams.update({
    'font.family': 'Liberation Serif',
    'axes.linewidth': 1.2,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
})

# ============================= STYLE CONFIG =================================
# Adjust these knobs to scale every visual element at once.

# --- box ---
BOX_WIDTH         = 0.55
BOX_ALPHA         = 0.65
BOX_EDGE_LW       = 1.2
MEDIAN_COLOR      = 'black'
MEDIAN_LW         = 1.5
WHISKER_COLOR     = 'black'
WHISKER_LW        = 1.0
WHISKER_LS        = '--'
CAP_COLOR         = 'black'
CAP_LW            = 1.0

# --- jitter scatter ---
JITTER_WIDTH      = 0.15       # ± horizontal jitter range
JITTER_SIZE       = 20         # marker area (s)
JITTER_COLOR      = '#333333'
JITTER_ALPHA      = 0.7

# --- p-value brackets ---
BRACKET_LW        = 1.0
BRACKET_COLOR     = 'black'
BRACKET_FONTSIZE  = 8
BRACKET_Y_START   = 1.08      # fraction of y_max for first bracket
BRACKET_Y_STEP    = 0.10      # fraction of y_max between stacked brackets
BRACKET_TIP_DROP  = 0.02      # fraction of y_max for tip descenders
BRACKET_TEXT_PAD   = 0.01     # fraction of y_max above bracket line

# --- axes / labels ---
TITLE_FONTSIZE    = 12
TITLE_FONTWEIGHT  = 'bold'
YLABEL_FONTSIZE   = 10
XLABEL_FONTSIZE   = 8
TICK_FONTSIZE     = 9
XLABEL_ROTATION   = 30
HEADROOM_FACTOR   = 1.18      # y-axis headroom multiplier for brackets

FIGURE_LABEL_FS   = 28

# ============================= COLOR PALETTES ===============================
# Six built-in palettes; pick one or supply your own dict/list.

PALETTES = {
    'pastel4': ['#77C4A8', '#E8C84A', '#E8924A', '#E8A0B5'],
    'cool4':   ['#4E79A7', '#59A14F', '#F28E2B', '#E15759'],
    'nature4': ['#8ECFC9', '#FFBE7A', '#FA7F6F', '#82B0D2'],
    'mono4':   ['#BBBBBB', '#999999', '#666666', '#333333'],
    'bright3': ['#66C2A5', '#FC8D62', '#8DA0CB'],
    'paired6': ['#A6CEE3', '#1F78B4', '#B2DF8A', '#33A02C',
                '#FB9A99', '#E31A1C'],
}


def _darken(hex_color, factor=0.7):
    """Darken a hex colour by *factor* (0–1, lower = darker)."""
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    return '#{:02X}{:02X}{:02X}'.format(
        int(r * factor), int(g * factor), int(b * factor))


def build_color_map(groups, palette='pastel4', custom_colors=None):
    """
    Return (face_colors, edge_colors) dicts keyed by group name.

    Parameters
    ----------
    groups : list[str]
    palette : str  — key in PALETTES, or 'auto' to cycle the first palette
                     that has enough colours.
    custom_colors : dict | list | None
        If dict  → {group: hex}.
        If list  → same length as groups.
        If None  → use *palette*.
    """
    if custom_colors is not None:
        if isinstance(custom_colors, dict):
            face = custom_colors
        else:
            face = dict(zip(groups, custom_colors))
    else:
        pal = PALETTES.get(palette, PALETTES['pastel4'])
        face = {g: pal[i % len(pal)] for i, g in enumerate(groups)}

    edge = {g: _darken(c) for g, c in face.items()}
    return face, edge


# ============================= CORE FUNCTIONS ===============================


def plot_box_jitter(ax, d, face_colors, edge_colors, show_ylabel=True):
    """
    Draw one box-jitter subplot on *ax*.

    Parameters
    ----------
    ax          : matplotlib Axes
    d           : dict with keys  panel_name, groups, data
                  and optional    y_label, p_annotations
    face_colors : dict {group: hex} — box face colours
    edge_colors : dict {group: hex} — box edge colours
    show_ylabel : bool — whether to display y-axis label
    """
    groups = d['groups']
    data_by_group = [np.asarray(d['data'][g], dtype=float) for g in groups]
    positions = list(range(len(groups)))

    # ① box plot layer --------------------------------------------------------
    bp = ax.boxplot(
        data_by_group,
        positions=positions,
        widths=BOX_WIDTH,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color=MEDIAN_COLOR, linewidth=MEDIAN_LW),
        whiskerprops=dict(color=WHISKER_COLOR, linewidth=WHISKER_LW,
                          linestyle=WHISKER_LS),
        capprops=dict(color=CAP_COLOR, linewidth=CAP_LW),
        zorder=2,
    )
    for patch, g in zip(bp['boxes'], groups):
        patch.set_facecolor(face_colors[g])
        patch.set_edgecolor(edge_colors[g])
        patch.set_alpha(BOX_ALPHA)
        patch.set_linewidth(BOX_EDGE_LW)

    # ② jitter scatter layer --------------------------------------------------
    for g_idx, g in enumerate(groups):
        vals = data_by_group[g_idx]
        jx = g_idx + np.random.uniform(-JITTER_WIDTH, JITTER_WIDTH, len(vals))
        ax.scatter(jx, vals,
                   c=JITTER_COLOR, s=JITTER_SIZE, alpha=JITTER_ALPHA,
                   edgecolors='none', zorder=5)

    # ③ p-value bracket annotations -------------------------------------------
    p_anns = d.get('p_annotations', [])
    if p_anns:
        y_max = max(arr.max() for arr in data_by_group if len(arr))
        for ann_idx, (g1, g2, p_text) in enumerate(p_anns):
            bar_top = y_max * BRACKET_Y_START + ann_idx * y_max * BRACKET_Y_STEP
            bar_tip = bar_top - y_max * BRACKET_TIP_DROP
            ax.plot([g1, g1, g2, g2],
                    [bar_tip, bar_top, bar_top, bar_tip],
                    lw=BRACKET_LW, color=BRACKET_COLOR, clip_on=False)
            ax.text((g1 + g2) / 2, bar_top + y_max * BRACKET_TEXT_PAD,
                    p_text, ha='center', va='bottom',
                    fontsize=BRACKET_FONTSIZE, color=BRACKET_COLOR)

    # ④ axes cosmetics --------------------------------------------------------
    ax.set_title(d['panel_name'], fontsize=TITLE_FONTSIZE,
                 fontweight=TITLE_FONTWEIGHT, pad=10)
    ax.set_xticks(positions)
    ax.set_xticklabels(groups, rotation=XLABEL_ROTATION, ha='right',
                       fontsize=XLABEL_FONTSIZE)
    ax.tick_params(axis='y', labelsize=TICK_FONTSIZE)

    y_label = d.get('y_label', '')
    if show_ylabel and y_label:
        ax.set_ylabel(y_label, fontsize=YLABEL_FONTSIZE)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # headroom for brackets
    ylo, yhi = ax.get_ylim()
    ax.set_ylim(ylo, yhi * HEADROOM_FACTOR)


def make_figure(subplot_data, nrows, ncols, out_path,
                palette='pastel4', custom_colors=None,
                figure_label='', figsize=None, dpi=300,
                wspace=0.35, hspace=0.35, sharey=False):
    """
    Assemble the full grid and save.

    Parameters
    ----------
    subplot_data  : list[dict]  — one dict per panel (see plot_box_jitter)
    nrows, ncols  : int         — grid dimensions
    out_path      : str | Path  — output file path (.png / .pdf / .svg)
    palette       : str         — key in PALETTES (ignored if custom_colors)
    custom_colors : dict | list — per-group colours  {group: hex} or [hex, …]
    figure_label  : str         — e.g. "Figure 1"  (top-right corner)
    figsize       : tuple       — (width, height) in inches; auto if None
    dpi           : int
    wspace, hspace: float       — subplot spacing
    sharey        : bool        — shared Y-axis across panels
    """
    # Derive global group list from the first panel (or union of all panels)
    all_groups = subplot_data[0]['groups']
    face_colors, edge_colors = build_color_map(
        all_groups, palette=palette, custom_colors=custom_colors)

    if figsize is None:
        figsize = (5 * ncols, 5 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharey=sharey)
    fig.subplots_adjust(wspace=wspace, hspace=hspace, top=0.92)

    if figure_label:
        fig.text(0.97, 0.99, figure_label, fontsize=FIGURE_LABEL_FS,
                 fontweight='bold', ha='right', va='top',
                 fontfamily='Liberation Serif')

    axes_flat = np.atleast_1d(axes).ravel()
    for idx, d in enumerate(subplot_data):
        # Show y-label only on leftmost column
        show_ylabel = (idx % ncols == 0)
        plot_box_jitter(axes_flat[idx], d,
                        face_colors, edge_colors, show_ylabel)

    # Hide unused axes
    for idx in range(len(subplot_data), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    from pathlib import Path
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    # Also save companion PDF if saving PNG
    if out_path.suffix.lower() == '.png':
        fig.savefig(out_path.with_suffix('.pdf'), bbox_inches='tight',
                    facecolor='white')
    plt.close()
    print(f'Saved -> {out_path}')


# ======================== DEMO DATA (EXAMPLE) ===============================
# Replace _demo_data() with your real DataFrame or dict loader.

def _demo_data():
    """
    3-panel demo: 4 groups × 3 indicators, simulating an AMD-style comparison.
    Returns (subplot_data, groups).
    """
    np.random.seed(42)

    groups = ['Normal', 'Early AMD', 'Intermediate AMD', 'Advanced AMD']
    n = 15  # samples per group

    panels = [
        {
            'panel_name': 'MP2',
            'groups': groups,
            'y_label': 'Macular Pigment (du)',
            'data': {
                'Normal':            np.clip(np.random.normal(42, 8, n), 0, None),
                'Early AMD':         np.clip(np.random.normal(38, 7, n), 0, None),
                'Intermediate AMD':  np.clip(np.random.normal(35, 9, n), 0, None),
                'Advanced AMD':      np.clip(np.random.normal(30, 8, n), 0, None),
            },
            'p_annotations': [(0, 3, 'p = 0.00031')],
        },
        {
            'panel_name': 'MP5',
            'groups': groups,
            'y_label': 'Macular Pigment (du)',
            'data': {
                'Normal':            np.clip(np.random.normal(35, 6, n), 0, None),
                'Early AMD':         np.clip(np.random.normal(28, 7, n), 0, None),
                'Intermediate AMD':  np.clip(np.random.normal(20, 5, n), 0, None),
                'Advanced AMD':      np.clip(np.random.normal(15, 4, n), 0, None),
            },
            'p_annotations': [(0, 3, 'p = 1.2e-06')],
        },
        {
            'panel_name': 'MP6',
            'groups': groups,
            'y_label': 'Macular Pigment (du)',
            'data': {
                'Normal':            np.clip(np.random.normal(12, 4, n), 0, None),
                'Early AMD':         np.clip(np.random.normal(10, 3, n), 0, None),
                'Intermediate AMD':  np.clip(np.random.normal(22, 8, n), 0, None),
                'Advanced AMD':      np.clip(np.random.normal(55, 18, n), 0, None),
            },
            'p_annotations': [(0, 3, 'p = 1.9e-09')],
        },
    ]
    return panels


# ============================= ENTRY POINT ==================================

if __name__ == '__main__':

    from pathlib import Path

    # ----- Configuration -----
    NROWS        = 1
    NCOLS        = 3
    FIGURE_LABEL = ''
    OUT_PATH     = Path(r'E:\ccsx\files\process') / 'box_jitter_grid_demo.png'
    FIGSIZE      = (14, 5)
    DPI          = 300

    # Palette: 'pastel4', 'cool4', 'nature4', 'mono4', 'bright3', 'paired6'
    # Or pass custom_colors={'Normal': '#77C4A8', ...}
    PALETTE      = 'pastel4'

    # ----- Build data -----
    subplot_data = _demo_data()       # <-- replace with your real data

    # ----- Draw & save -----
    make_figure(subplot_data, NROWS, NCOLS, OUT_PATH,
                palette=PALETTE, figure_label=FIGURE_LABEL,
                figsize=FIGSIZE, dpi=DPI)
