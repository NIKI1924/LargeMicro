"""
SDNet Paper Figures - 8 figures x 6 journal color schemes.
Font: Times New Roman (English, default), SimSun/宋体 (Chinese station names).
No (a)(b)(c) sub-labels.
"""

import os, json, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects

warnings.filterwarnings('ignore')
np.random.seed(42)

# ============================================================
# Paths
# ============================================================
FIG_DIR = os.path.dirname(os.path.abspath(__file__))
SDNET_DIR = os.path.dirname(FIG_DIR)
DATA_DIR = os.path.join(SDNET_DIR, 'results_server')

# ============================================================
# Fonts
# ============================================================
_simsun_path = r'C:\Windows\Fonts\simsun.ttc'
CJK   = fm.FontProperties(fname=_simsun_path, size=10)
CJK_S = fm.FontProperties(fname=_simsun_path, size=9)
CJK_XS= fm.FontProperties(fname=_simsun_path, size=8)
CJK_L = fm.FontProperties(fname=_simsun_path, size=11)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.linewidth': 0.6,
    'lines.linewidth': 1.2,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.unicode_minus': False,
    'mathtext.fontset': 'stix',
})

# ============================================================
# 6 Journal Color Schemes (ggsci standard)
# ============================================================
SCHEMES = {
    'Nature': {
        'colors': ['#E64B35', '#4DBBD5', '#00A087', '#3C5488',
                    '#F39B7F', '#8491B4', '#91D1C2', '#DC0000'],
        'cmap': 'RdYlBu', 'cmap_scatter': 'YlOrRd',
        'baseline': '#8491B4', 'best': '#E64B35', 'model': '#4DBBD5',
    },
    'Science': {
        'colors': ['#3B4992', '#EE0000', '#008B45', '#631879',
                    '#008280', '#BB0021', '#5F559B', '#A20056'],
        'cmap': 'coolwarm', 'cmap_scatter': 'inferno',
        'baseline': '#5F559B', 'best': '#EE0000', 'model': '#3B4992',
    },
    'Lancet': {
        'colors': ['#00468B', '#ED0000', '#42B540', '#0099B4',
                    '#925E9F', '#FDAF91', '#AD002A', '#ADB6B6'],
        'cmap': 'RdBu', 'cmap_scatter': 'hot_r',
        'baseline': '#ADB6B6', 'best': '#ED0000', 'model': '#00468B',
    },
    'JAMA': {
        'colors': ['#374E55', '#DF8F44', '#00A1D5', '#B24745',
                    '#79AF97', '#6A6599', '#80796B'],
        'cmap': 'BrBG', 'cmap_scatter': 'OrRd',
        'baseline': '#80796B', 'best': '#B24745', 'model': '#00A1D5',
    },
    'NEJM': {
        'colors': ['#BC3C29', '#0072B5', '#E18727', '#20854E',
                    '#7876B1', '#6F99AD', '#FFDC91', '#EE4C97'],
        'cmap': 'RdYlGn', 'cmap_scatter': 'YlGnBu',
        'baseline': '#6F99AD', 'best': '#BC3C29', 'model': '#0072B5',
    },
    'JCO': {
        'colors': ['#0073C2', '#EFC000', '#868686', '#CD534C',
                    '#7AA6DC', '#003C67', '#8F7700', '#3B3B3B'],
        'cmap': 'PiYG', 'cmap_scatter': 'PuRd',
        'baseline': '#868686', 'best': '#CD534C', 'model': '#0073C2',
    },
}

# ============================================================
# Data
# ============================================================
def load_json(path):
    with open(os.path.join(DATA_DIR, path), 'r', encoding='utf-8') as f:
        return json.load(f)

comp = load_json('model_comparison.json')
TA_STD = comp['ta_std']

ALL_MODELS = []
for bname in ['nearest', 'bilinear', 'mlp']:
    if bname in comp['baselines']:
        m = comp['baselines'][bname]
        ALL_MODELS.append({
            'name': bname.capitalize(), 'rmse': m['rmse'], 'mae': m['mae'],
            'r2': m['r2'], 'type': 'baseline'
        })
for m in comp['models']:
    ALL_MODELS.append({
        'name': m['model'].upper(), 'rmse': m['rmse'], 'mae': m['mae'],
        'r2': m['r2'], 'params': m['params'], 'train_s': m['train_s'],
        'infer_us': m['infer_us'], 'type': 'model'
    })

STATION_NAMES_CN = ['实验站', '王庄', '育苗园', '槐桥', '南里岳',
                    '安寨', '白寨', '大河道', '侯村', '依庄']

MODEL_FILES = {
    'CNN': 'sdnet_cnn/result.json',
    'Mamba': 'sdnet_mamba/result.json',
    'KAN': 'sdnet_kan/result.json',
    'UNet': 'sdnet_unet/result.json',
    'ConvNeXt': 'sdnet_convnext/result.json',
}

STATIONS = {
    'Shiyanzan':   {'lat': 36.8675, 'lon': 115.0119, 'cn': '实验站'},
    'Wangzhuang':  {'lat': 36.8633, 'lon': 115.0300, 'cn': '王庄'},
    'Yumiaoyuan':  {'lat': 36.8089, 'lon': 114.9983, 'cn': '育苗园'},
    'Huaiqiao':    {'lat': 36.7628, 'lon': 115.0000, 'cn': '槐桥'},
    'Nanliyue':    {'lat': 36.7744, 'lon': 115.0072, 'cn': '南里岳'},
    'Anzhai':      {'lat': 36.6853, 'lon': 114.9581, 'cn': '安寨'},
    'Baizhai':     {'lat': 36.7006, 'lon': 114.9203, 'cn': '白寨'},
    'Dahedao':     {'lat': 36.6733, 'lon': 114.9278, 'cn': '大河道'},
    'Houcun':      {'lat': 36.6492, 'lon': 115.1078, 'cn': '侯村'},
    'Yizhuang':    {'lat': 36.6272, 'lon': 115.1553, 'cn': '依庄'},
}
ERA5_LATS = np.array([37.5, 37.25, 37.0, 36.75, 36.5, 36.25, 36.0])
ERA5_LONS = np.array([114.25, 114.5, 114.75, 115.0, 115.25, 115.5, 115.75])


def savefig(fig, name, scheme_name):
    out = os.path.join(FIG_DIR, f'{name}_{scheme_name}.png')
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def set_cjk_ticklabels(ax, labels, axis='x', **kwargs):
    """Set tick labels with CJK font."""
    if axis == 'x':
        ax.set_xticklabels(labels, fontproperties=CJK_S, **kwargs)
    else:
        ax.set_yticklabels(labels, fontproperties=CJK_S, **kwargs)


# ============================================================
# Figure 1: Station-Grid Map (two panels)
# ============================================================
# Township-station mapping
TOWNSHIP_STATION = {
    '曲周镇': '实验站', '依庄乡': '依庄', '侯村镇': '侯村',
    '安寨镇': '安寨', '槐桥乡': '槐桥', '白寨乡': '白寨',
    '南里岳乡': '南里岳', '大河道乡': '大河道',
    '河南疃镇': None, '第四疃镇': None,
}

def fig1_station_map(scheme_name, S):
    import geopandas as gpd
    from pyproj import Transformer
    try:
        import contextily as ctx
    except ImportError:
        ctx = None

    boundary_path = os.path.join(SDNET_DIR, 'processed', 'quzhou_boundary.geojson')
    gdf = gpd.read_file(boundary_path, encoding='utf-8').set_crs(epsg=4326, allow_override=True)

    township_path = os.path.join(SDNET_DIR, 'processed', 'quzhou_townships.geojson')
    gdf_twn = gpd.read_file(township_path, encoding='utf-8').set_crs(epsg=4326, allow_override=True)

    # Color palette for townships (cycle scheme colors)
    twn_colors = (S['colors'] * 3)[:len(gdf_twn)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5),
                                    gridspec_kw={'width_ratios': [1, 1]})

    # ---- Left: Satellite + township overlay ----
    to_merc = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    gdf_merc = gdf.to_crs(epsg=3857)
    gdf_twn_merc = gdf_twn.to_crs(epsg=3857)

    # Township fill with transparency
    for i, row in gdf_twn_merc.iterrows():
        gpd.GeoDataFrame([row], crs=gdf_twn_merc.crs).plot(
            ax=ax1, color=twn_colors[i], alpha=0.25, zorder=2)
    # Township boundaries
    gdf_twn_merc.boundary.plot(ax=ax1, color='white', linewidth=0.8, alpha=0.7, zorder=3)
    # County boundary on top
    gdf_merc.boundary.plot(ax=ax1, color=S['colors'][0], linewidth=2.5, zorder=5)

    # View tightly framing Quzhou
    view_lon = (114.78, 115.28)
    view_lat = (36.55, 36.98)

    # ERA5 grid points within view
    vis_lats = [lat for lat in ERA5_LATS if view_lat[0] - 0.15 <= lat <= view_lat[1] + 0.15]
    vis_lons = [lon for lon in ERA5_LONS if view_lon[0] - 0.15 <= lon <= view_lon[1] + 0.15]
    for lat in vis_lats:
        for lon in vis_lons:
            x, y = to_merc.transform(lon, lat)
            ax1.scatter(x, y, c='white', s=30, marker='+', linewidths=1.0,
                        zorder=4, alpha=0.9)

    # Stations
    for name, info in STATIONS.items():
        x, y = to_merc.transform(info['lon'], info['lat'])
        ax1.scatter(x, y, c='#FFD700', s=90, marker='*',
                    edgecolors='black', linewidths=0.6, zorder=6)

    # Township labels at centroids
    for i, row in gdf_twn_merc.iterrows():
        cx, cy = row.geometry.centroid.x, row.geometry.centroid.y
        twn_name = gdf_twn.iloc[i]['乡']
        ax1.text(cx, cy, twn_name, fontsize=7, fontproperties=CJK_XS,
                 ha='center', va='center', color='white', fontweight='bold',
                 zorder=7, path_effects=[
                     matplotlib.patheffects.withStroke(linewidth=2, foreground='black')])

    x0, y0 = to_merc.transform(view_lon[0], view_lat[0])
    x1, y1 = to_merc.transform(view_lon[1], view_lat[1])
    ax1.set_xlim(x0, x1)
    ax1.set_ylim(y0, y1)

    if ctx:
        try:
            ctx.add_basemap(ax1, source=ctx.providers.Esri.WorldImagery, zoom=12)
        except:
            ax1.set_facecolor('#2D4A2D')
    else:
        ax1.set_facecolor('#2D4A2D')

    xtick_lons = [114.85, 114.95, 115.05, 115.15]
    ytick_lats = [36.6, 36.7, 36.8, 36.9]
    ax1.set_xticks([to_merc.transform(lon, 36.75)[0] for lon in xtick_lons])
    ax1.set_xticklabels([f'{lon}\u00b0E' for lon in xtick_lons])
    ax1.set_yticks([to_merc.transform(115.0, lat)[1] for lat in ytick_lats])
    ax1.set_yticklabels([f'{lat}\u00b0N' for lat in ytick_lats])

    legend_a = [
        Line2D([0], [0], color=S['colors'][0], linewidth=2.5, label='County boundary'),
        Line2D([0], [0], color='white', linewidth=0.8, label='Township boundary'),
        Line2D([0], [0], marker='+', color='white', markeredgecolor='gray',
               markersize=8, linewidth=0, label='ERA5 grid (0.25\u00b0)'),
        Line2D([0], [0], marker='*', color='#FFD700', markeredgecolor='black',
               markersize=10, linewidth=0, label='Weather stations'),
    ]
    ax1.legend(handles=legend_a, loc='upper left', framealpha=0.85,
               edgecolor='gray', fontsize=7.5)
    ax1.spines['top'].set_visible(True)
    ax1.spines['right'].set_visible(True)

    # ---- Right: Township + grid + stations detail ----
    ax2.spines['top'].set_visible(True)
    ax2.spines['right'].set_visible(True)

    # Township fill
    for i, row in gdf_twn.iterrows():
        gpd.GeoDataFrame([row], crs=gdf_twn.crs).plot(
            ax=ax2, color=twn_colors[i], alpha=0.15, zorder=1)
    # Township boundaries
    gdf_twn.boundary.plot(ax=ax2, color='gray', linewidth=0.8, alpha=0.6, zorder=2)
    # County boundary
    gdf.boundary.plot(ax=ax2, color=S['colors'][0], linewidth=2.0, zorder=3)

    # ERA5 grid points + cells
    half_res = 0.125
    detail_lats = [lat for lat in ERA5_LATS if 36.4 <= lat <= 37.15]
    detail_lons = [lon for lon in ERA5_LONS if 114.6 <= lon <= 115.45]

    for lat in detail_lats:
        for lon in detail_lons:
            ax2.plot(lon, lat, 'k+', markersize=8, markeredgewidth=0.9, zorder=4)
            rect = mpatches.Rectangle(
                (lon - half_res, lat - half_res), 0.25, 0.25,
                linewidth=0.3, edgecolor='gray', facecolor='none', alpha=0.3, zorder=2)
            ax2.add_patch(rect)

    # Station markers with labels
    offsets = {
        'Shiyanzan': (0.015, 0.012), 'Wangzhuang': (0.015, -0.018),
        'Yumiaoyuan': (-0.08, 0.012), 'Huaiqiao': (0.015, -0.018),
        'Nanliyue': (0.015, 0.01), 'Anzhai': (-0.08, 0.01),
        'Baizhai': (-0.08, -0.015), 'Dahedao': (-0.10, -0.015),
        'Houcun': (0.015, 0.01), 'Yizhuang': (0.015, -0.015),
    }

    for i, (name, info) in enumerate(STATIONS.items()):
        ax2.scatter(info['lon'], info['lat'], c=S['colors'][i % len(S['colors'])],
                    s=70, marker='o', edgecolors='black', linewidths=0.8, zorder=6)
        dx, dy = offsets[name]
        ax2.annotate(info['cn'], (info['lon'], info['lat']),
                     xytext=(info['lon'] + dx, info['lat'] + dy),
                     zorder=7, fontproperties=CJK_XS,
                     bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                               edgecolor='gray', alpha=0.85))

    # 5x5 neighborhood highlight
    n5_lat_lo = ERA5_LATS[5] - half_res
    n5_lat_hi = ERA5_LATS[1] + half_res
    n5_lon_lo = ERA5_LONS[1] - half_res
    n5_lon_hi = ERA5_LONS[5] + half_res
    rect_5x5 = mpatches.Rectangle(
        (n5_lon_lo, n5_lat_lo), n5_lon_hi - n5_lon_lo, n5_lat_hi - n5_lat_lo,
        linewidth=2.0, edgecolor=S['colors'][1], facecolor=S['colors'][1],
        alpha=0.08, linestyle='--', zorder=5)
    ax2.add_patch(rect_5x5)

    ax2.scatter([115.0], [36.75], c=S['colors'][1], s=130, marker='+',
                linewidths=2.5, zorder=7)
    ax2.annotate('', xy=(115.0, 36.75),
                 xytext=(STATIONS['Shiyanzan']['lon'], STATIONS['Shiyanzan']['lat']),
                 arrowprops=dict(arrowstyle='->', color=S['colors'][1], lw=1.2, ls='--'))

    ax2.text(n5_lon_lo + 0.03, 36.98,
             '5\u00d75 neighborhood\n(25 grid points)',
             fontsize=8, color=S['colors'][1], fontweight='bold', va='top', zorder=8,
             bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                       edgecolor=S['colors'][1], alpha=0.9))

    # Township name labels at centroids (right panel)
    for i, row in gdf_twn.iterrows():
        cx, cy = row.geometry.centroid.x, row.geometry.centroid.y
        twn_name = row['乡']
        ax2.text(cx, cy, twn_name, fontsize=7, fontproperties=CJK_XS,
                 ha='center', va='center', color='#333333', fontstyle='italic',
                 zorder=8, alpha=0.7)

    ax2.set_xlim(114.70, 115.40)
    ax2.set_ylim(36.55, 36.98)
    ax2.set_xlabel('Longitude (\u00b0E)', fontsize=11)
    ax2.set_ylabel('Latitude (\u00b0N)', fontsize=11)
    ax2.set_aspect('equal')

    legend_b = [
        Line2D([0], [0], color=S['colors'][0], linewidth=2, label='County boundary'),
        Line2D([0], [0], color='gray', linewidth=0.8, label='Township boundary'),
        Line2D([0], [0], marker='+', color='k', markersize=7, linewidth=0,
               label='ERA5 grid points'),
        Line2D([0], [0], marker='o', color='gray', markeredgecolor='black',
               markersize=6, linewidth=0, label='Weather stations'),
        mpatches.Patch(edgecolor=S['colors'][1], facecolor=S['colors'][1], alpha=0.15,
                       linestyle='--', label='5\u00d75 patch example'),
    ]
    ax2.legend(handles=legend_b, loc='lower left', framealpha=0.9,
               edgecolor='gray', fontsize=7)

    plt.tight_layout()
    savefig(fig, 'fig1_station_map', scheme_name)


# ============================================================
# Figure 2: ERA5 vs Station Temperature
# ============================================================
def fig2_era5_vs_station(scheme_name, S):
    import xarray as xr
    import pandas as pd
    import matplotlib.dates as mdates

    surface_ds = xr.open_dataset(os.path.join(SDNET_DIR, 'processed', 'era5_surface.nc'))
    era5_t2m = surface_ds['t2m'].sel(latitude=36.75, longitude=115.0)
    era5_times = pd.DatetimeIndex(surface_ds.valid_time.values)
    era5_df = pd.DataFrame({'time': era5_times, 'Ta_ERA5': era5_t2m.values})

    base = r'F:\LargeMicroDATA\QUZHOU\processed\final'
    dfs = []
    for f in ['train_data.csv', 'test_data.csv']:
        dfs.append(pd.read_csv(os.path.join(base, f), encoding='utf-8-sig'))
    df_all = pd.concat(dfs, ignore_index=True)
    df_all['time'] = pd.to_datetime(df_all['time'])
    station_col = [c for c in df_all.columns if c.endswith('_Ta')][0]
    df_all['time'] = df_all['time'] - pd.Timedelta(hours=8)
    df_all = df_all[['time', station_col]].dropna()
    df_all['hour'] = df_all['time'].dt.floor('h')
    station_hourly = df_all.groupby('hour')[station_col].mean().reset_index()
    station_hourly.columns = ['time', 'Ta_station']

    merged_full = pd.merge(era5_df, station_hourly, on='time', how='inner').dropna()
    mask = (merged_full['time'] >= '2023-01-10') & (merged_full['time'] <= '2023-01-16 23:00')
    merged = merged_full[mask].copy()
    merged['time_bj'] = merged['time'] + pd.Timedelta(hours=8)

    rmse = np.sqrt(np.mean((merged['Ta_ERA5'] - merged['Ta_station']) ** 2))
    bias = np.mean(merged['Ta_ERA5'] - merged['Ta_station'])
    corr = merged['Ta_ERA5'].corr(merged['Ta_station'])
    surface_ds.close()

    c_sta, c_era5 = S['colors'][0], S['colors'][1]

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), height_ratios=[3, 1],
                              sharex=True, gridspec_kw={'hspace': 0.08})

    ax = axes[0]
    ax.plot(merged['time_bj'], merged['Ta_station'], color=c_sta, linewidth=1.3,
            label='Station obs.', zorder=3)
    ax.plot(merged['time_bj'], merged['Ta_ERA5'], color=c_era5, linewidth=1.3,
            linestyle='--', label='ERA5 t2m', zorder=3)
    ax.fill_between(merged['time_bj'], merged['Ta_station'], merged['Ta_ERA5'],
                    alpha=0.12, color='gray', zorder=2)
    ax.set_ylabel('Temperature (\u00b0C)', fontsize=11)
    ax.legend(loc='upper right', framealpha=0.9, fontsize=9)
    ax.grid(True, alpha=0.25, linewidth=0.5)

    metrics_text = f'RMSE = {rmse:.2f} \u00b0C\nBias = {bias:+.2f} \u00b0C\nR = {corr:.4f}'
    ax.text(0.02, 0.95, metrics_text, transform=ax.transAxes,
            fontsize=9, va='top', fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow',
                      edgecolor='gray', alpha=0.9))

    ax2 = axes[1]
    diff = merged['Ta_ERA5'].values - merged['Ta_station'].values
    colors_bar = [c_era5 if d >= 0 else c_sta for d in diff]
    ax2.bar(merged['time_bj'], diff, width=0.035, color=colors_bar, alpha=0.7, zorder=3)
    ax2.axhline(y=0, color='black', linewidth=0.5)
    ax2.axhline(y=bias, color='gray', linewidth=1.0, linestyle='--', alpha=0.7,
                label=f'Mean bias = {bias:+.2f} \u00b0C')
    ax2.set_ylabel('ERA5 - Obs (\u00b0C)')
    ax2.set_xlabel('Date (Beijing Time)', fontsize=11)
    ax2.legend(loc='lower right', fontsize=8, framealpha=0.9)
    ax2.grid(True, alpha=0.25, linewidth=0.5)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    ax2.xaxis.set_major_locator(mdates.DayLocator())
    plt.xticks(rotation=30)

    plt.tight_layout()
    savefig(fig, 'fig2_era5_vs_station', scheme_name)


# ============================================================
# Figure 3: Horizontal Bar - Model RMSE Comparison
# ============================================================
def fig3_bar_rmse(scheme_name, S):
    models = sorted(ALL_MODELS, key=lambda x: x['rmse'], reverse=True)
    names = [m['name'] for m in models]
    rmses = [m['rmse'] * TA_STD for m in models]

    colors = []
    best_rmse = min(x['rmse'] for x in ALL_MODELS)
    for m in models:
        if m['rmse'] == best_rmse:
            colors.append(S['best'])
        elif m['type'] == 'baseline':
            colors.append(S['baseline'])
        else:
            colors.append(S['model'])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.barh(range(len(names)), rmses, color=colors, edgecolor='white',
                   height=0.65, zorder=3)

    for i, (bar, val) in enumerate(zip(bars, rmses)):
        ax.text(val + 0.02, i, f'{val:.2f}', va='center', fontsize=9,
                fontweight='bold' if colors[i] == S['best'] else 'normal')

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xlabel('RMSE (\u00b0C)', fontsize=11)
    ax.set_xlim(0, max(rmses) * 1.15)
    ax.grid(axis='x', alpha=0.2, zorder=0)
    ax.invert_yaxis()

    legend_elements = [
        mpatches.Patch(color=S['baseline'], label='Baseline'),
        mpatches.Patch(color=S['model'], label='Deep Learning'),
        mpatches.Patch(color=S['best'], label='Best (ConvNeXt)'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', framealpha=0.9, fontsize=8)

    savefig(fig, 'fig3_model_rmse_bar', scheme_name)


# ============================================================
# Figure 4: Heatmap - Model x Station R2
# ============================================================
def fig4_heatmap(scheme_name, S):
    model_names = list(MODEL_FILES.keys())
    r2_matrix = np.zeros((len(model_names), len(STATION_NAMES_CN)))

    for i, (mname, fpath) in enumerate(MODEL_FILES.items()):
        data = load_json(fpath)
        for j, sname in enumerate(STATION_NAMES_CN):
            if sname in data['per_station']:
                r2_matrix[i, j] = data['per_station'][sname]['r2']

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(True)

    vmin, vmax = 0.82, 0.97
    im = ax.imshow(r2_matrix, cmap=S['cmap'], aspect='auto', vmin=vmin, vmax=vmax)

    for i in range(len(model_names)):
        for j in range(len(STATION_NAMES_CN)):
            val = r2_matrix[i, j]
            color = 'white' if val < 0.87 else 'black'
            ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                    fontsize=8, color=color, fontweight='bold' if val < 0.87 else 'normal')

    ax.set_xticks(range(len(STATION_NAMES_CN)))
    set_cjk_ticklabels(ax, STATION_NAMES_CN, axis='x', rotation=30, ha='right')
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels(model_names, fontsize=10)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label('R\u00b2', fontsize=10)

    savefig(fig, 'fig4_station_heatmap', scheme_name)


# ============================================================
# Figure 5: Raincloud - Error Distribution by Model
# ============================================================
def fig5_raincloud(scheme_name, S):
    model_names = list(MODEL_FILES.keys())
    colors = S['colors'][:5]

    all_station_rmse = {}
    for mname, fpath in MODEL_FILES.items():
        data = load_json(fpath)
        rmses = []
        for sname in STATION_NAMES_CN:
            if sname in data['per_station']:
                rmses.append(data['per_station'][sname]['rmse'] * TA_STD)
        all_station_rmse[mname] = rmses

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (mname, rmses) in enumerate(all_station_rmse.items()):
        rmses = np.array(rmses)
        c = colors[i]

        parts = ax.violinplot([rmses], positions=[i], showextrema=False, widths=0.6)
        for pc in parts['bodies']:
            m = np.mean(pc.get_paths()[0].vertices[:, 0])
            pc.get_paths()[0].vertices[:, 0] = np.clip(
                pc.get_paths()[0].vertices[:, 0], m, None)
            pc.set_facecolor(c)
            pc.set_alpha(0.35)
            pc.set_edgecolor('none')

        ax.boxplot([rmses], positions=[i], widths=0.15,
                   showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=c, alpha=0.7),
                   medianprops=dict(color='black', linewidth=1.5),
                   whiskerprops=dict(color=c, linewidth=1.2),
                   capprops=dict(color=c, linewidth=1.2))

        jitter = np.random.uniform(-0.18, -0.05, len(rmses))
        ax.scatter(i + jitter, rmses, s=35, color=c,
                   alpha=0.7, edgecolors='white', linewidths=0.5, zorder=5)

        max_idx = np.argmax(rmses)
        if rmses[max_idx] > np.median(rmses) * 1.5:
            ax.annotate(STATION_NAMES_CN[max_idx],
                       (i + jitter[max_idx], rmses[max_idx]),
                       xytext=(i + 0.35, rmses[max_idx]),
                       arrowprops=dict(arrowstyle='->', color='gray', lw=0.8),
                       va='center', color='gray', fontproperties=CJK_XS)

    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels(model_names, fontsize=11)
    ax.set_ylabel('Per-Station RMSE (\u00b0C)', fontsize=11)
    ax.grid(axis='y', alpha=0.2, zorder=0)

    savefig(fig, 'fig5_raincloud_error', scheme_name)


# ============================================================
# Figure 6: Density Scatter - ConvNeXt Pred vs True
# ============================================================
def fig6_scatter(scheme_name, S):
    pred_path = os.path.join(DATA_DIR, 'sdnet_convnext', 'test_predictions.npz')
    data = np.load(pred_path)
    pred = data['pred'] * TA_STD + 16.495
    true = data['true'] * TA_STD + 16.495

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(True)

    hb = ax.hexbin(true, pred, gridsize=60, cmap=S['cmap_scatter'], mincnt=1,
                   linewidths=0.2, edgecolors='face')

    lims = [min(true.min(), pred.min()) - 1, max(true.max(), pred.max()) + 1]
    ax.plot(lims, lims, 'k--', lw=1.0, alpha=0.6, label='1:1 line')

    rmse = np.sqrt(np.mean((pred - true) ** 2))
    mae = np.mean(np.abs(pred - true))
    r2 = 1 - np.sum((true - pred)**2) / np.sum((true - np.mean(true))**2)
    bias_val = np.mean(pred - true)

    metrics_text = (
        f'N = {len(pred):,}\n'
        f'RMSE = {rmse:.2f} \u00b0C\n'
        f'MAE = {mae:.2f} \u00b0C\n'
        f'R\u00b2 = {r2:.4f}\n'
        f'Bias = {bias_val:+.2f} \u00b0C'
    )
    ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes,
            fontsize=9, va='top', fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor='gray', alpha=0.9))

    cb = fig.colorbar(hb, ax=ax, shrink=0.8)
    cb.set_label('Count', fontsize=9)

    ax.set_xlabel('Observed Temperature (\u00b0C)', fontsize=11)
    ax.set_ylabel('Predicted Temperature (\u00b0C)', fontsize=11)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect('equal')
    ax.legend(loc='lower right', fontsize=9)

    savefig(fig, 'fig6_scatter_pred_true', scheme_name)


# ============================================================
# Figure 7: Diverging Bar - Improvement over Nearest (%)
# ============================================================
def fig7_improvement(scheme_name, S):
    nearest_rmse = comp['baselines']['nearest']['rmse']
    items = []
    for m in ALL_MODELS:
        if m['name'] != 'Nearest':
            imp = (nearest_rmse - m['rmse']) / nearest_rmse * 100
            items.append((m['name'], imp, m['type']))

    items.sort(key=lambda x: x[1])
    names = [x[0] for x in items]
    imps = [x[1] for x in items]
    colors_bar = [S['best'] if x[1] == max(imps) else
                  S['model'] if x[2] == 'model' else S['baseline']
                  for x in items]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(range(len(names)), imps, color=colors_bar,
                   edgecolor='white', height=0.6, zorder=3)

    for i, (bar, val) in enumerate(zip(bars, imps)):
        ax.text(val + 0.3, i, f'{val:+.1f}%', va='center', fontsize=9,
                fontweight='bold' if colors_bar[i] == S['best'] else 'normal')

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xlabel('RMSE Improvement over Nearest (%)', fontsize=11)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.grid(axis='x', alpha=0.2, zorder=0)

    savefig(fig, 'fig7_improvement_bar', scheme_name)


# ============================================================
# Figure 8: Ablation - Station Embedding
# ============================================================
def fig8_ablation(scheme_name, S):
    abl = load_json('ablation_results.json')
    results = {r['model']: r for r in abl['results']}
    ta_std = abl['ta_std']

    c = S['colors']
    configs = [
        ('CNN\n+Embed', 'cnn_embed', c[0]),
        ('CNN\nNo-Embed', 'cnn_no_embed', c[4] if len(c) > 4 else c[0]),
        ('ConvNeXt\n+Embed', 'convnext_embed', c[1]),
        ('ConvNeXt\nNo-Embed', 'convnext_no_embed', c[5] if len(c) > 5 else c[1]),
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    for i, (label, key, color) in enumerate(configs):
        r = results[key]
        rmses = []
        for sname in STATION_NAMES_CN:
            if sname in r['per_station']:
                rmses.append(r['per_station'][sname]['rmse'] * ta_std)
        rmses = np.array(rmses)

        parts = ax.violinplot([rmses], positions=[i], showextrema=False, widths=0.6)
        for pc in parts['bodies']:
            pc.set_facecolor(color)
            pc.set_alpha(0.3)
            pc.set_edgecolor(color)

        ax.boxplot([rmses], positions=[i], widths=0.2, showfliers=False,
                   patch_artist=True,
                   boxprops=dict(facecolor=color, alpha=0.6),
                   medianprops=dict(color='black', linewidth=1.5),
                   whiskerprops=dict(color=color),
                   capprops=dict(color=color))

        jitter = np.random.uniform(-0.12, 0.12, len(rmses))
        ax.scatter(i + jitter, rmses, s=40, color=color, alpha=0.8,
                   edgecolors='white', linewidths=0.5, zorder=5)

        overall = r['test']['rmse'] * ta_std
        ax.text(i, max(rmses) + 0.15, f'{overall:.2f}\u00b0C',
                ha='center', fontsize=9, fontweight='bold', color=color)

    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels([c[0] for c in configs], fontsize=9)
    ax.set_ylabel('Per-Station RMSE (\u00b0C)', fontsize=11)
    ax.grid(axis='y', alpha=0.2, zorder=0)

    # Bracket annotations
    ax.annotate('', xy=(0, -0.12), xytext=(1, -0.12),
               xycoords=('data', 'axes fraction'), textcoords=('data', 'axes fraction'),
               arrowprops=dict(arrowstyle='-', color=S['colors'][0], lw=1.5))
    ax.text(0.5, -0.16, 'CNN', ha='center', va='top', fontsize=9, color=S['colors'][0],
           transform=ax.get_xaxis_transform())
    ax.annotate('', xy=(2, -0.12), xytext=(3, -0.12),
               xycoords=('data', 'axes fraction'), textcoords=('data', 'axes fraction'),
               arrowprops=dict(arrowstyle='-', color=S['colors'][1], lw=1.5))
    ax.text(2.5, -0.16, 'ConvNeXt', ha='center', va='top', fontsize=9, color=S['colors'][1],
           transform=ax.get_xaxis_transform())

    savefig(fig, 'fig8_ablation_violin', scheme_name)


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    print("Generating SDNet paper figures (8 figs x 6 schemes)...\n")

    fig_funcs = [
        ('fig1', fig1_station_map),
        ('fig2', fig2_era5_vs_station),
        ('fig3', fig3_bar_rmse),
        ('fig4', fig4_heatmap),
        ('fig5', fig5_raincloud),
        ('fig6', fig6_scatter),
        ('fig7', fig7_improvement),
        ('fig8', fig8_ablation),
    ]

    for sname, scheme in SCHEMES.items():
        print(f"\n=== Scheme: {sname} ===")
        for fname, func in fig_funcs:
            try:
                func(sname, scheme)
                print(f"  {fname} OK")
            except Exception as e:
                print(f"  {fname} FAILED: {e}")

    print(f"\nDone! Files saved to: {FIG_DIR}")
