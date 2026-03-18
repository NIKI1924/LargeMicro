#!/usr/bin/env python3
"""
论文图4-1 & 图4-5 复合图生成
  - 图4-1: Baseline模型性能总览 (4子图)
  - 图4-5: 极端天气案例分析 (5子图)
英文: Liberation Serif | 中文: Noto Serif CJK SC (FontProperties)
输出: 300dpi PNG -> /home/deploy/weatherxrx/LargeMicro4090/figures/
"""

import os, sys, json
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')

# --- template imports (templates may set Times New Roman) ---
sys.path.insert(0, '/home/deploy/weatherxrx/LargeMicro4090/code/templates')
try:
    from line_comparison import plot_line_comparison
    from heatmap import plot_heatmap
    from grouped_boxplot import plot_grouped_boxplot
    from annotated_timeseries import plot_annotated_timeseries
except ImportError as e:
    print(f'[WARN] Template import failed: {e}', flush=True)

# --- Override font AFTER template imports ---
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import matplotlib.gridspec as gridspec
import seaborn as sns

CJK_FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc'

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'axes.unicode_minus': False,
    'font.size': 11,
    'axes.linewidth': 1.0,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
})

# Chinese FontProperties at various sizes
ZH    = FontProperties(fname=CJK_FONT_PATH, size=11)
ZH_S  = FontProperties(fname=CJK_FONT_PATH, size=9)
ZH_T  = FontProperties(fname=CJK_FONT_PATH, size=13)
ZH_XS = FontProperties(fname=CJK_FONT_PATH, size=8)
ZH_L  = FontProperties(fname=CJK_FONT_PATH, size=7)   # labels on map

# ── Paths ────────────────────────────────────────────────────
BASE_DIR   = '/home/deploy/weatherxrx/LargeMicro4090'
DATA_DIR   = os.path.join(BASE_DIR, 'results/figure_data')
RESULT_DIR = os.path.join(BASE_DIR, 'results')
FIG_DIR    = os.path.join(BASE_DIR, 'figures')
PRED_DIR   = os.path.join(DATA_DIR, 'predictions')
DYN_DIR    = os.path.join(DATA_DIR, 'adaptation_dynamics')
os.makedirs(FIG_DIR, exist_ok=True)

# ── Data loading ─────────────────────────────────────────────
baseline_full = pd.read_csv(os.path.join(RESULT_DIR, 'baseline_results.csv'))
manifest      = pd.read_csv(os.path.join(DATA_DIR, 'manifest.csv'))
ablation      = pd.read_csv(os.path.join(RESULT_DIR, 'scenarios', 'ablation_results.csv'))

with open(os.path.join(BASE_DIR, 'data/normalization_params.json')) as _f:
    _norm = json.load(_f)
TA_MEAN = _norm['Ta']['mean']   # 16.499
TA_STD  = _norm['Ta']['std']    # 10.820

# ── Constants ────────────────────────────────────────────────
STATIONS = {
    '实验站': (36.8675, 115.0119), '王庄': (36.8633, 115.0300),
    '育苗园': (36.8089, 114.9983), '槐桥': (36.7628, 115.0000),
    '南里岳': (36.7744, 115.0072), '安寨': (36.6853, 114.9581),
    '白寨': (36.7006, 114.9203), '大河道': (36.6733, 114.9278),
    '侯村': (36.6492, 115.1078), '依庄': (36.6272, 115.1553),
}

MODELS_5     = ['TimeMixer', 'PatchTST', 'iTransformer', 'DLinear', 'TimesNet']
MODEL_COLORS = {
    'TimeMixer': '#E15759', 'PatchTST': '#4E79A7',
    'iTransformer': '#59A14F', 'DLinear': '#F28E2B', 'TimesNet': '#76B7B2',
}
COOL4 = ['#4E79A7', '#59A14F', '#F28E2B', '#E15759']
HORIZONS = [24, 48, 96, 336]

# ── Helpers ──────────────────────────────────────────────────

def semi_open(ax):
    """Remove top and right spines for a semi-open axis look."""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def add_panel_label(ax, label, x=-0.08, y=1.06):
    """Place bold panel label (e.g. 'a)') at top-left of axes."""
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='top', ha='left')


def save(fig, name):
    """Save figure as 300 dpi PNG."""
    out = os.path.join(FIG_DIR, f'{name}.png')
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    sz = os.path.getsize(out) / 1024
    print(f'  Saved {name}.png ({sz:.0f} KB)', flush=True)


# ╔═══════════════════════════════════════════════════════════╗
# ║  图 4-1  Baseline模型性能总览  (2×2, ~16×12)              ║
# ╚═══════════════════════════════════════════════════════════╝
def fig41():
    print('\n' + '=' * 55, flush=True)
    print('Generating Fig 4-1: Baseline Overview (4 panels)', flush=True)
    print('=' * 55, flush=True)

    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 2, hspace=0.32, wspace=0.30,
                           left=0.07, right=0.96, top=0.95, bottom=0.06)

    # ----------------------------------------------------------
    # a) Line chart: MSE vs Horizon with std bands
    # ----------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    for model in MODELS_5:
        means, stds = [], []
        for h in HORIZONS:
            rows = baseline_full[
                (baseline_full['model'] == model) & (baseline_full['horizon'] == h)
            ]
            means.append(rows['MSE'].mean())
            stds.append(rows['MSE'].std())
        means = np.array(means)
        stds  = np.array(stds)
        ax_a.plot(HORIZONS, means, 'o-', color=MODEL_COLORS[model],
                  label=model, linewidth=2, markersize=6, zorder=3)
        ax_a.fill_between(HORIZONS, means - stds, means + stds,
                          alpha=0.13, color=MODEL_COLORS[model])

    ax_a.set_xlabel('Prediction Horizon (steps, 30 min/step)', fontsize=11)
    ax_a.set_ylabel('MSE', fontsize=11)
    ax_a.set_xticks(HORIZONS)
    ax_a.set_xticklabels(['24\n(12 h)', '48\n(24 h)', '96\n(48 h)', '336\n(7 d)'],
                          fontsize=10)
    ax_a.legend(fontsize=9, frameon=True, fancybox=True, edgecolor='#cccccc')
    ax_a.grid(True, alpha=0.25, linestyle='--')
    ax_a.set_ylim(bottom=0)
    semi_open(ax_a)
    add_panel_label(ax_a, 'a)')

    # ----------------------------------------------------------
    # b) Heatmap: 5 models × 4 horizons MSE
    # ----------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    heat_data = np.zeros((len(MODELS_5), len(HORIZONS)))
    for mi, model in enumerate(MODELS_5):
        for hi, h in enumerate(HORIZONS):
            rows = baseline_full[
                (baseline_full['model'] == model) & (baseline_full['horizon'] == h)
            ]
            heat_data[mi, hi] = rows['MSE'].mean()

    sns.heatmap(heat_data, ax=ax_b,
                annot=True, fmt='.4f', cmap='YlOrRd',
                xticklabels=['H=24', 'H=48', 'H=96', 'H=336'],
                yticklabels=MODELS_5,
                linewidths=0.5, linecolor='white',
                cbar_kws={'label': 'MSE', 'shrink': 0.85})
    ax_b.set_xlabel('Horizon', fontsize=11)
    ax_b.set_ylabel('')
    ax_b.tick_params(axis='y', rotation=0)
    add_panel_label(ax_b, 'b)')

    # ----------------------------------------------------------
    # c) Cartopy map: 10 stations, bubble = mean MSE (TimeMixer H=24)
    # ----------------------------------------------------------
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
    except ImportError:
        print('[ERROR] cartopy not available, skipping panel c)', flush=True)
        ax_c = fig.add_subplot(gs[1, 0])
        ax_c.text(0.5, 0.5, 'Cartopy not installed', ha='center', va='center',
                  transform=ax_c.transAxes, fontsize=14)
        add_panel_label(ax_c, 'c)')
        # still continue to d)
        _do_panel_d(fig, gs)
        save(fig, 'fig4-1_baseline_overview')
        return

    # Use offline satellite basemap (imshow approach, no online tiles needed)
    from PIL import Image as _PILImage
    import pyproj as _pyproj

    _EXT_WM = [12782717.114186592, 12836528.782099357, 4373421.010364644, 4432124.648087658]
    _tf = _pyproj.Transformer.from_crs('EPSG:4326', 'EPSG:3857', always_xy=True)
    _inv_tf = _pyproj.Transformer.from_crs('EPSG:3857', 'EPSG:4326', always_xy=True)

    _sat_path = os.path.join(BASE_DIR, 'figures', 'basemap_satellite.png')
    _sat_img = np.array(_PILImage.open(_sat_path))

    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.imshow(_sat_img, extent=_EXT_WM, aspect='auto', zorder=0)
    ax_c.set_xlim(_EXT_WM[0], _EXT_WM[1])
    ax_c.set_ylim(_EXT_WM[2], _EXT_WM[3])

    # Lat/lon axis labels
    import matplotlib.ticker as _mticker
    def _fmt_lon(x, pos):
        lon, _ = _inv_tf.transform(x, _EXT_WM[2])
        return f'{lon:.2f}\u00b0E'
    def _fmt_lat(y, pos):
        _, lat = _inv_tf.transform(_EXT_WM[0], y)
        return f'{lat:.2f}\u00b0N'
    ax_c.xaxis.set_major_formatter(_mticker.FuncFormatter(_fmt_lon))
    ax_c.yaxis.set_major_formatter(_mticker.FuncFormatter(_fmt_lat))
    ax_c.tick_params(labelsize=8)

    # Compute per-station mean MSE for TimeMixer H=24
    station_mse = {}
    for stn in STATIONS:
        rows = baseline_full[
            (baseline_full['model'] == 'TimeMixer') &
            (baseline_full['horizon'] == 24) &
            (baseline_full['station'] == stn)
        ]
        if len(rows) > 0:
            station_mse[stn] = rows['MSE'].mean()
        else:
            station_mse[stn] = np.nan

    # Remove NaN stations
    valid_stations = {k: v for k, v in station_mse.items() if not np.isnan(v)}
    if not valid_stations:
        # If no station-level data (station col may not exist in baseline),
        # fall back: use overall MSE and uniform size
        overall_mse = baseline_full[
            (baseline_full['model'] == 'TimeMixer') &
            (baseline_full['horizon'] == 24)
        ]['MSE'].mean()
        valid_stations = {stn: overall_mse for stn in STATIONS}

    mse_vals = np.array(list(valid_stations.values()))
    mse_min, mse_max = mse_vals.min(), mse_vals.max()
    # Scale bubble sizes: 60 to 300
    if mse_max > mse_min:
        sizes = 60 + 240 * (mse_vals - mse_min) / (mse_max - mse_min)
    else:
        sizes = np.full_like(mse_vals, 150.0)

    # Convert to Web Mercator for plotting on satellite image
    lons_wm = []
    lats_wm = []
    for s in valid_stations:
        lat, lon = STATIONS[s]
        x, y = _tf.transform(lon, lat)
        lons_wm.append(x)
        lats_wm.append(y)

    sc = ax_c.scatter(lons_wm, lats_wm, s=sizes, c=mse_vals,
                      cmap='YlOrRd', edgecolors='white', linewidths=0.8,
                      alpha=0.85, zorder=5)
    cbar_c = plt.colorbar(sc, ax=ax_c, shrink=0.75, pad=0.04)
    cbar_c.set_label('MSE', fontsize=10)

    # Station name labels with manual offsets (in degrees, converted to meters)
    LABEL_OFFSETS = {
        '实验站': (0.012, 0.006), '王庄': (0.012, -0.015),
        '育苗园': (-0.06, 0.006), '槐桥': (0.012, 0.006),
        '南里岳': (-0.06, -0.010), '安寨': (-0.06, 0.006),
        '白寨': (-0.06, -0.012), '大河道': (0.012, 0.006),
        '侯村': (0.012, -0.012), '依庄': (0.012, 0.006),
    }
    for stn in valid_stations:
        lat, lon = STATIONS[stn]
        x, y = _tf.transform(lon, lat)
        dx_deg, dy_deg = LABEL_OFFSETS.get(stn, (0.012, 0.005))
        dx_m = dx_deg * 111000 * np.cos(np.radians(lat))
        dy_m = dy_deg * 111000
        ax_c.text(x + dx_m, y + dy_m, stn,
                  fontproperties=ZH_XS, fontsize=7, color='white',
                  zorder=6,
                  bbox=dict(boxstyle='round,pad=0.12', facecolor='black',
                            edgecolor='white', alpha=0.7, linewidth=0.3))
    add_panel_label(ax_c, 'c)', x=-0.05, y=1.04)

    # ----------------------------------------------------------
    # d) Boxplot: TimeMixer H=24, 10 stations' MSE distribution
    # ----------------------------------------------------------
    _do_panel_d(fig, gs)

    save(fig, 'fig4-1_baseline_overview')


def _do_panel_d(fig, gs):
    """Panel d) – boxplot of per-station MSE for TimeMixer H=24."""
    ax_d = fig.add_subplot(gs[1, 1])

    station_names = list(STATIONS.keys())
    box_data = []
    valid_names = []
    for stn in station_names:
        rows = baseline_full[
            (baseline_full['model'] == 'TimeMixer') &
            (baseline_full['horizon'] == 24)
        ]
        # If station column exists
        if 'station' in rows.columns:
            stn_rows = rows[rows['station'] == stn]
            if len(stn_rows) > 0:
                box_data.append(stn_rows['MSE'].values)
                valid_names.append(stn)
        else:
            # Fallback: cannot split by station, show overall distribution
            break

    if len(box_data) == 0:
        # Fallback: single box from all TimeMixer H=24
        rows = baseline_full[
            (baseline_full['model'] == 'TimeMixer') &
            (baseline_full['horizon'] == 24)
        ]
        box_data = [rows['MSE'].values]
        valid_names = ['All Stations']

    bp = ax_d.boxplot(box_data, patch_artist=True, widths=0.6,
                      medianprops=dict(color='black', linewidth=1.5),
                      flierprops=dict(marker='o', markersize=4,
                                      markerfacecolor='#E15759', alpha=0.6))

    # Color boxes
    for patch in bp['boxes']:
        patch.set_facecolor('#E15759')
        patch.set_alpha(0.35)
        patch.set_edgecolor('#333333')

    ax_d.set_xticklabels(valid_names, fontproperties=ZH_S,
                          rotation=40, ha='right')
    ax_d.set_ylabel('MSE', fontsize=11)
    ax_d.set_xlabel('')
    ax_d.grid(True, axis='y', alpha=0.25, linestyle='--')
    semi_open(ax_d)
    add_panel_label(ax_d, 'd)')


# ╔═══════════════════════════════════════════════════════════╗
# ║  图 4-5  极端天气案例分析  (3×2 layout, 5 panels, ~16×14) ║
# ╚═══════════════════════════════════════════════════════════╝
def fig45():
    print('\n' + '=' * 55, flush=True)
    print('Generating Fig 4-5: Extreme Weather Case (5 panels)', flush=True)
    print('=' * 55, flush=True)

    # ── Pre-compute AgriTTA improvement data ─────────────────
    # Scene C improvement: ablation configs A_Base vs D_+预适应
    abl_base_cfg = 'A_Base'
    abl_agri_cfg = 'D_+预适应'

    # Per-station improvement for TimeMixer in Scene C
    station_improvements = {}
    station_base_rmse = {}
    for stn in STATIONS:
        base_rows = ablation[
            (ablation['ablation'] == abl_base_cfg) &
            (ablation['station'] == stn) &
            (ablation['model'] == 'TimeMixer')
        ]
        agri_rows = ablation[
            (ablation['ablation'] == abl_agri_cfg) &
            (ablation['station'] == stn) &
            (ablation['model'] == 'TimeMixer')
        ]
        if len(base_rows) > 0 and len(agri_rows) > 0:
            b_mse = base_rows['MSE'].mean()
            a_mse = agri_rows['MSE'].mean()
            station_improvements[stn] = (b_mse - a_mse) / b_mse * 100 if b_mse > 0 else 0.0
            # Use RMSE_real if available
            if 'RMSE_real' in base_rows.columns:
                station_base_rmse[stn] = base_rows['RMSE_real'].mean()
            else:
                station_base_rmse[stn] = np.sqrt(b_mse) * TA_STD  # approximate
        else:
            # Try across all models
            base_rows_all = ablation[
                (ablation['ablation'] == abl_base_cfg) & (ablation['station'] == stn)
            ]
            agri_rows_all = ablation[
                (ablation['ablation'] == abl_agri_cfg) & (ablation['station'] == stn)
            ]
            if len(base_rows_all) > 0 and len(agri_rows_all) > 0:
                b_mse = base_rows_all['MSE'].mean()
                a_mse = agri_rows_all['MSE'].mean()
                station_improvements[stn] = (b_mse - a_mse) / b_mse * 100 if b_mse > 0 else 0.0
                if 'RMSE_real' in base_rows_all.columns:
                    station_base_rmse[stn] = base_rows_all['RMSE_real'].mean()
                else:
                    station_base_rmse[stn] = np.sqrt(b_mse) * TA_STD
            else:
                station_improvements[stn] = 0.0
                station_base_rmse[stn] = 1.0

    # ── Build figure ─────────────────────────────────────────
    fig = plt.figure(figsize=(16, 14))
    gs = gridspec.GridSpec(3, 2, height_ratios=[1.0, 1.0, 1.0],
                           hspace=0.33, wspace=0.28,
                           left=0.06, right=0.96, top=0.96, bottom=0.05)

    # ----------------------------------------------------------
    # a) Top row spanning full width: Satellite basemap
    # ----------------------------------------------------------
    from PIL import Image as _PILImage5
    import pyproj as _pyproj5
    import matplotlib.ticker as _mticker5

    _EXT5 = [12782717.114186592, 12836528.782099357, 4373421.010364644, 4432124.648087658]
    _tf5 = _pyproj5.Transformer.from_crs('EPSG:4326', 'EPSG:3857', always_xy=True)
    _inv5 = _pyproj5.Transformer.from_crs('EPSG:3857', 'EPSG:4326', always_xy=True)

    _sat5 = np.array(_PILImage5.open(os.path.join(BASE_DIR, 'figures', 'basemap_satellite.png')))

    ax_a = fig.add_subplot(gs[0, :])
    ax_a.imshow(_sat5, extent=_EXT5, aspect='auto', zorder=0)
    ax_a.set_xlim(_EXT5[0], _EXT5[1])
    ax_a.set_ylim(_EXT5[2], _EXT5[3])

    def _fmtlon5(x, pos):
        lon, _ = _inv5.transform(x, _EXT5[2])
        return f'{lon:.2f}\u00b0E'
    def _fmtlat5(y, pos):
        _, lat = _inv5.transform(_EXT5[0], y)
        return f'{lat:.2f}\u00b0N'
    ax_a.xaxis.set_major_formatter(_mticker5.FuncFormatter(_fmtlon5))
    ax_a.yaxis.set_major_formatter(_mticker5.FuncFormatter(_fmtlat5))
    ax_a.tick_params(labelsize=8)

    # Bubble: size = Base RMSE, color = improvement rate
    imp_vals = np.array([station_improvements[s] for s in STATIONS])
    rmse_vals = np.array([station_base_rmse[s] for s in STATIONS])

    # Scale bubble sizes: 100 to 400 based on RMSE
    rmse_min, rmse_max = rmse_vals.min(), rmse_vals.max()
    if rmse_max > rmse_min:
        sizes = 100 + 300 * (rmse_vals - rmse_min) / (rmse_max - rmse_min)
    else:
        sizes = np.full_like(rmse_vals, 200.0)

    lons5_wm, lats5_wm = [], []
    for s in STATIONS:
        lat, lon = STATIONS[s]
        x, y = _tf5.transform(lon, lat)
        lons5_wm.append(x); lats5_wm.append(y)

    sc = ax_a.scatter(lons5_wm, lats5_wm, s=sizes, c=imp_vals,
                      cmap='RdYlGn', edgecolors='white', linewidths=1.0,
                      alpha=0.85, zorder=5, vmin=0, vmax=60)
    cbar_a = plt.colorbar(sc, ax=ax_a, shrink=0.7, pad=0.03, aspect=20)
    cbar_a.set_label('AgriTTA Improvement (%)', fontsize=10)

    # Station labels with manual offsets
    LABEL_OFFSETS_5 = {
        '实验站': (0.015, 0.008), '王庄': (0.015, -0.018),
        '育苗园': (-0.07, 0.005), '槐桥': (0.015, 0.005),
        '南里岳': (-0.07, -0.012), '安寨': (-0.07, 0.005),
        '白寨': (-0.07, -0.014), '大河道': (0.015, 0.005),
        '侯村': (0.015, -0.014), '依庄': (0.015, 0.005),
    }
    for i, stn in enumerate(STATIONS):
        lat, lon = STATIONS[stn]
        x, y = _tf5.transform(lon, lat)
        imp_val = station_improvements.get(stn, 0)
        dx_deg, dy_deg = LABEL_OFFSETS_5.get(stn, (0.015, 0.005))
        dx_m = dx_deg * 111000 * np.cos(np.radians(lat))
        dy_m = dy_deg * 111000
        ax_a.text(x + dx_m, y + dy_m, f'{stn} ({imp_val:+.0f}%)',
                  fontproperties=ZH_XS, fontsize=7, color='white',
                  zorder=6,
                  bbox=dict(boxstyle='round,pad=0.12', facecolor='black',
                            edgecolor='white', alpha=0.7, linewidth=0.3))

        # Title in Chinese
        ax_a.set_title('场景C 各站AgriTTA改进率与Base RMSE分布',
                        fontproperties=ZH_T, pad=10)
    else:
        ax_a.text(0.5, 0.5, 'Cartopy not installed', ha='center', va='center',
                  transform=ax_a.transAxes, fontsize=14)
    add_panel_label(ax_a, 'a)', x=-0.03, y=1.04)

    # ----------------------------------------------------------
    # Helper: load & denormalize predictions for a station
    # ----------------------------------------------------------
    def load_pred(station, method):
        fname = f'C_TimeMixer_{station}_{method}.npz'
        fpath = os.path.join(PRED_DIR, fname)
        d = np.load(fpath)
        pred = d['pred'][:, :, 0] * TA_STD + TA_MEAN   # [N, 24]
        true = d['true'][:, :, 0] * TA_STD + TA_MEAN
        return pred, true

    # ----------------------------------------------------------
    # b) Middle-left: Time series – 安寨 station
    # ----------------------------------------------------------
    ax_b = fig.add_subplot(gs[1, 0])
    _plot_timeseries_panel(ax_b, '安寨', load_pred, n_samples=50)
    add_panel_label(ax_b, 'b)')

    # ----------------------------------------------------------
    # c) Middle-right: Time series – 南里岳 station
    # ----------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 1])
    _plot_timeseries_panel(ax_c, '南里岳', load_pred, n_samples=50)
    add_panel_label(ax_c, 'c)')

    # ----------------------------------------------------------
    # d) Bottom-left: Error histogram – 安寨
    # ----------------------------------------------------------
    ax_d = fig.add_subplot(gs[2, 0])
    _plot_error_histogram(ax_d, '安寨', load_pred)
    add_panel_label(ax_d, 'd)')

    # ----------------------------------------------------------
    # e) Bottom-right: Bar chart – per-station improvement
    # ----------------------------------------------------------
    ax_e = fig.add_subplot(gs[2, 1])
    _plot_improvement_bars(ax_e, station_improvements)
    add_panel_label(ax_e, 'e)')

    save(fig, 'fig4-5_extreme_weather')


def _plot_timeseries_panel(ax, station, load_fn, n_samples=50):
    """
    Plot prediction time series for a station: Observed, Base, AgriTTA.
    Select ~n_samples consecutive samples around the temperature peak.
    """
    try:
        base_pred, true_vals = load_fn(station, 'Base')
        agri_pred, _         = load_fn(station, 'AgriTTA')
    except FileNotFoundError as e:
        ax.text(0.5, 0.5, f'Data not found:\n{e}',
                ha='center', va='center', transform=ax.transAxes, fontsize=9)
        semi_open(ax)
        return

    # Use first timestep (t=0) across all samples
    t_true = true_vals[:, 0]   # [N]
    t_base = base_pred[:, 0]
    t_agri = agri_pred[:, 0]

    # Find peak temperature region and select n_samples around it
    peak_idx = np.argmax(t_true)
    start = max(0, peak_idx - n_samples // 2)
    end   = min(len(t_true), start + n_samples)
    if end - start < n_samples:
        start = max(0, end - n_samples)

    t_true = t_true[start:end]
    t_base = t_base[start:end]
    t_agri = t_agri[start:end]
    x_hours = np.arange(len(t_true)) * 0.5  # 30-min intervals -> hours

    # Plot lines
    ax.plot(x_hours, t_true, 'k-',  linewidth=2.0, label='Observed', zorder=4)
    ax.plot(x_hours, t_base, '--',  color='#888888', linewidth=1.3,
            label='Base', alpha=0.85, zorder=3)
    ax.plot(x_hours, t_agri, '-',   color='#E15759', linewidth=1.5,
            label='AgriTTA', alpha=0.92, zorder=3)

    # 35 C threshold
    ax.axhline(y=35, color='red', linestyle=':', alpha=0.45, linewidth=1)
    y_top = max(t_true.max(), t_agri.max(), t_base.max()) + 2
    if y_top > 35:
        ax.axhspan(35, y_top, alpha=0.05, color='red')
    ax.text(x_hours[1], 35.4, '35 \u00b0C',
            fontsize=8, color='red', alpha=0.7, style='italic')

    # Annotate peak
    pk_local = np.argmax(t_true)
    ax.annotate(f'Peak: {t_true[pk_local]:.1f} \u00b0C',
                xy=(x_hours[pk_local], t_true[pk_local]),
                xytext=(x_hours[pk_local] + 1.5, t_true[pk_local] + 1.2),
                fontsize=8, color='#E15759', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#E15759', lw=1.2))

    # Annotate max error point (Base)
    errors = np.abs(t_base - t_true)
    worst = np.argmax(errors)
    ax.annotate(f'Max Err: {errors[worst]:.1f} \u00b0C',
                xy=(x_hours[worst], t_base[worst]),
                xytext=(x_hours[worst] - 2.5, t_base[worst] - 2.5),
                fontsize=8, color='#888888',
                arrowprops=dict(arrowstyle='->', color='#888888', lw=1.0))

    # Labels & styling
    ax.set_xlabel('Time (hours)', fontsize=10)
    ax.set_ylabel('Temperature (\u00b0C)', fontsize=10)
    ax.set_title(f'{station}', fontproperties=ZH_T)
    ax.legend(fontsize=8, loc='lower right', frameon=True, edgecolor='#cccccc')
    ax.grid(True, alpha=0.2, linestyle='--')
    semi_open(ax)


def _plot_error_histogram(ax, station, load_fn):
    """
    Error histogram: |Base - true| vs |AgriTTA - true| for all samples,
    first timestep, Ta variable.
    """
    try:
        base_pred, true_vals = load_fn(station, 'Base')
        agri_pred, _         = load_fn(station, 'AgriTTA')
    except FileNotFoundError as e:
        ax.text(0.5, 0.5, f'Data not found:\n{e}',
                ha='center', va='center', transform=ax.transAxes, fontsize=9)
        semi_open(ax)
        return

    # First timestep, all samples
    err_base = np.abs(base_pred[:, 0] - true_vals[:, 0])
    err_agri = np.abs(agri_pred[:, 0] - true_vals[:, 0])

    # Determine bins
    max_err = max(err_base.max(), err_agri.max())
    bins = np.linspace(0, min(max_err, np.percentile(np.concatenate([err_base, err_agri]), 99)),
                       40)

    ax.hist(err_base, bins=bins, alpha=0.5, color='#888888', edgecolor='white',
            linewidth=0.5, label=f'Base (mean={err_base.mean():.2f} \u00b0C)', density=False)
    ax.hist(err_agri, bins=bins, alpha=0.5, color='#E15759', edgecolor='white',
            linewidth=0.5, label=f'AgriTTA (mean={err_agri.mean():.2f} \u00b0C)', density=False)

    # Vertical mean lines
    ax.axvline(err_base.mean(), color='#888888', linestyle='--', linewidth=1.2, alpha=0.7)
    ax.axvline(err_agri.mean(), color='#E15759', linestyle='--', linewidth=1.2, alpha=0.7)

    ax.set_xlabel('Absolute Error (\u00b0C)', fontsize=10)
    ax.set_ylabel('Count', fontsize=10)

    # Title with station name in Chinese
    title_text = f'{station} '
    ax.set_title(title_text, fontproperties=ZH_T)
    ax.text(0.98, 0.98, 'Error Distribution (t=0)', fontsize=9,
            ha='right', va='top', transform=ax.transAxes, style='italic')

    ax.legend(fontsize=8, loc='upper right', frameon=True, edgecolor='#cccccc')
    ax.grid(True, axis='y', alpha=0.2, linestyle='--')
    semi_open(ax)


def _plot_improvement_bars(ax, station_improvements):
    """
    Bar chart: per-station AgriTTA improvement rate for TimeMixer Scene C.
    """
    stn_names = list(station_improvements.keys())
    imp_vals  = [station_improvements[s] for s in stn_names]

    # Sort by improvement (descending)
    order = np.argsort(imp_vals)[::-1]
    stn_names = [stn_names[i] for i in order]
    imp_vals  = [imp_vals[i] for i in order]

    x = np.arange(len(stn_names))
    colors = ['#59A14F' if v >= 0 else '#E15759' for v in imp_vals]

    bars = ax.bar(x, imp_vals, width=0.65, color=colors, edgecolor='white',
                  linewidth=0.5, alpha=0.85)

    # Value labels on top of bars
    for i, (rect, v) in enumerate(zip(bars, imp_vals)):
        y_pos = v + (0.5 if v >= 0 else -1.5)
        ax.text(i, y_pos, f'{v:.1f}%', ha='center', va='bottom' if v >= 0 else 'top',
                fontsize=8, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(stn_names, fontproperties=ZH_S, rotation=40, ha='right')
    ax.set_ylabel('Improvement (%)', fontsize=10)
    ax.set_title('AgriTTA Improvement by Station (Scene C, TimeMixer)',
                  fontsize=10, fontweight='bold')
    ax.axhline(y=0, color='black', linewidth=0.8)
    ax.grid(True, axis='y', alpha=0.2, linestyle='--')
    semi_open(ax)


# ╔═══════════════════════════════════════════════════════════╗
# ║  Main                                                     ║
# ╚═══════════════════════════════════════════════════════════╝
def main():
    print('=' * 60, flush=True)
    print('Composite Figure Generator: Fig 4-1 & Fig 4-5', flush=True)
    print(f'Output directory: {FIG_DIR}', flush=True)
    print('=' * 60, flush=True)

    fig41()
    fig45()

    print('\n' + '=' * 60, flush=True)
    print('Generated files:', flush=True)
    for f in sorted(os.listdir(FIG_DIR)):
        if 'fig4-1' in f or 'fig4-5' in f:
            sz = os.path.getsize(os.path.join(FIG_DIR, f))
            print(f'  {f} ({sz / 1024:.0f} KB)', flush=True)
    print('=' * 60, flush=True)
    print('Done.', flush=True)


if __name__ == '__main__':
    main()
