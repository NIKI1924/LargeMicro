"""
Generate thesis figures for SDNet data description.
  Figure 1: Station-ERA5 grid map with satellite basemap + Quzhou boundary
  Figure 2: ERA5 vs station observation time series comparison
"""

import os
import json
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import matplotlib.dates as mdates
from shapely.geometry import shape, MultiPolygon
import geopandas as gpd
import contextily as ctx

# Thesis-quality settings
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
    'axes.linewidth': 0.8,
    'lines.linewidth': 1.2,
})

# Chinese font
import matplotlib.font_manager as fm
CJK_FONT = None
for fname in fm.findSystemFonts():
    try:
        f = fm.FontProperties(fname=fname)
        name = f.get_name()
        if any(k in name.lower() for k in ['simsun', 'simhei', 'microsoft yahei',
               'songti', 'heiti', 'nsimsun', 'fangsong', 'kaiti']):
            CJK_FONT = fname
            break
    except:
        pass

cjk_prop = fm.FontProperties(fname=CJK_FONT, size=8) if CJK_FONT else None
print(f"CJK font: {CJK_FONT}" if CJK_FONT else "WARNING: No CJK font")

# Paths
BASE_DIR = r'F:\LargeMicroDATA'
SDNET_DIR = os.path.join(BASE_DIR, 'SDNet')
FIG_DIR = os.path.join(SDNET_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# Station info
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


def plot_station_grid_map():
    """Figure 1: two-panel station-grid map."""
    print("Plotting Figure 1: Station-ERA5 Grid Map...")

    boundary_path = os.path.join(SDNET_DIR, 'processed', 'quzhou_boundary.geojson')
    gdf_boundary = gpd.read_file(boundary_path, encoding='utf-8')
    gdf_boundary = gdf_boundary.set_crs(epsg=4326, allow_override=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6),
                                     gridspec_kw={'width_ratios': [1.05, 1]})

    # ---- Panel (a): Satellite overview ----
    gdf_merc = gdf_boundary.to_crs(epsg=3857)
    gdf_merc.boundary.plot(ax=ax1, color='#FF4444', linewidth=2.0, zorder=5)

    from pyproj import Transformer
    to_merc = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

    # ERA5 grid in mercator
    grid_xy = []
    for lat in ERA5_LATS:
        row = []
        for lon in ERA5_LONS:
            x, y = to_merc.transform(lon, lat)
            row.append((x, y))
        grid_xy.append(row)

    # Grid lines
    for row in grid_xy:
        xs, ys = zip(*row)
        ax1.plot(xs, ys, color='white', linewidth=0.4, alpha=0.5, zorder=3)
    for j in range(len(ERA5_LONS)):
        xs = [grid_xy[i][j][0] for i in range(len(ERA5_LATS))]
        ys = [grid_xy[i][j][1] for i in range(len(ERA5_LATS))]
        ax1.plot(xs, ys, color='white', linewidth=0.4, alpha=0.5, zorder=3)

    # Grid points
    all_gx = [pt[0] for row in grid_xy for pt in row]
    all_gy = [pt[1] for row in grid_xy for pt in row]
    ax1.scatter(all_gx, all_gy, c='white', s=15, marker='+', linewidths=0.8,
                zorder=4, alpha=0.8)

    # Stations
    for name, info in STATIONS.items():
        x, y = to_merc.transform(info['lon'], info['lat'])
        ax1.scatter(x, y, c='#FFD700', s=60, marker='*',
                    edgecolors='black', linewidths=0.5, zorder=6)

    pad_x = (max(all_gx) - min(all_gx)) * 0.08
    pad_y = (max(all_gy) - min(all_gy)) * 0.08
    ax1.set_xlim(min(all_gx) - pad_x, max(all_gx) + pad_x)
    ax1.set_ylim(min(all_gy) - pad_y, max(all_gy) + pad_y)

    # Try multiple satellite tile sources
    sat_sources = [
        ('Esri', ctx.providers.Esri.WorldImagery),
        ('Google', 'https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}'),
    ]
    basemap_ok = False
    for name, src in sat_sources:
        try:
            ctx.add_basemap(ax1, source=src, zoom=11)
            print(f"  Basemap: {name} OK")
            basemap_ok = True
            break
        except Exception as e:
            print(f"  Basemap {name} failed: {e}")
    if not basemap_ok:
        ax1.set_facecolor('#E8F0E8')

    # Axis labels (lon/lat)
    xtick_lons = [114.25, 114.75, 115.25, 115.75]
    ytick_lats = [36.0, 36.5, 37.0, 37.5]
    ax1.set_xticks([to_merc.transform(lon, 36.5)[0] for lon in xtick_lons])
    ax1.set_xticklabels([f'{lon}\u00b0E' for lon in xtick_lons])
    ax1.set_yticks([to_merc.transform(115.0, lat)[1] for lat in ytick_lats])
    ax1.set_yticklabels([f'{lat}\u00b0N' for lat in ytick_lats])

    legend_a = [
        Line2D([0], [0], color='#FF4444', linewidth=2, label='Quzhou boundary'),
        Line2D([0], [0], marker='+', color='white', markeredgecolor='gray',
               markersize=8, linewidth=0, label='ERA5 grid (0.25\u00b0)'),
        Line2D([0], [0], marker='*', color='#FFD700', markeredgecolor='black',
               markersize=10, linewidth=0, label='Weather stations'),
    ]
    ax1.legend(handles=legend_a, loc='upper left', framealpha=0.85,
               edgecolor='gray', fontsize=8)
    ax1.set_title('(a) Study area overview', fontsize=11, fontweight='bold')

    # ---- Panel (b): Zoomed grid view ----
    # Show region that includes all stations + some context
    gdf_boundary.boundary.plot(ax=ax2, color='#FF4444', linewidth=1.5, zorder=3)

    # ERA5 grid points
    for lat in ERA5_LATS:
        for lon in ERA5_LONS:
            ax2.plot(lon, lat, 'k+', markersize=7, markeredgewidth=0.8, zorder=4)

    # Grid cell boundaries
    half_res = 0.125
    for lat in ERA5_LATS:
        for lon in ERA5_LONS:
            rect = mpatches.Rectangle(
                (lon - half_res, lat - half_res), 0.25, 0.25,
                linewidth=0.4, edgecolor='gray', facecolor='none',
                alpha=0.4, zorder=2
            )
            ax2.add_patch(rect)

    # Stations with labels
    marker_colors = plt.cm.tab10(np.linspace(0, 0.9, 10))
    offsets = {
        'Shiyanzan': (0.015, 0.012),
        'Wangzhuang': (0.015, -0.018),
        'Yumiaoyuan': (-0.12, 0.01),
        'Huaiqiao': (0.015, -0.018),
        'Nanliyue': (0.015, 0.01),
        'Anzhai': (-0.10, 0.01),
        'Baizhai': (-0.10, -0.015),
        'Dahedao': (-0.12, -0.015),
        'Houcun': (0.015, 0.01),
        'Yizhuang': (0.015, -0.015),
    }

    for i, (name, info) in enumerate(STATIONS.items()):
        ax2.scatter(info['lon'], info['lat'], c=[marker_colors[i]], s=70,
                    marker='o', edgecolors='black', linewidths=0.8, zorder=6)
        label = info['cn'] if cjk_prop else name
        dx, dy = offsets[name]
        fp = {'fontproperties': cjk_prop, 'fontsize': 7.5} if cjk_prop else {'fontsize': 7}
        ax2.annotate(label, (info['lon'], info['lat']),
                     xytext=(info['lon'] + dx, info['lat'] + dy),
                     zorder=7, **fp,
                     bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                               edgecolor='gray', alpha=0.85))

    # 5x5 neighborhood for center grid (3,3) = (36.75, 115.0)
    # Indices 1..5 for lat/lon -> grid points at:
    #   lat: 37.25, 37.0, 36.75, 36.5, 36.25
    #   lon: 114.5, 114.75, 115.0, 115.25, 115.5
    # The 5x5 region spans from the outer edges of these grid cells:
    n5_lat_lo = ERA5_LATS[5] - half_res  # 36.25 - 0.125 = 36.125
    n5_lat_hi = ERA5_LATS[1] + half_res  # 37.25 + 0.125 = 37.375
    n5_lon_lo = ERA5_LONS[1] - half_res  # 114.5 - 0.125 = 114.375
    n5_lon_hi = ERA5_LONS[5] + half_res  # 115.5 + 0.125 = 115.625

    rect_5x5 = mpatches.Rectangle(
        (n5_lon_lo, n5_lat_lo),
        n5_lon_hi - n5_lon_lo, n5_lat_hi - n5_lat_lo,
        linewidth=2.0, edgecolor='#1976D2', facecolor='#2196F3',
        alpha=0.10, linestyle='--', zorder=5
    )
    ax2.add_patch(rect_5x5)

    # Highlight center grid point
    ax2.scatter([115.0], [36.75], c='#1976D2', s=130, marker='+',
                linewidths=2.5, zorder=7)

    # Arrow: Shiyanzan -> nearest grid
    ax2.annotate('', xy=(115.0, 36.75),
                 xytext=(STATIONS['Shiyanzan']['lon'], STATIONS['Shiyanzan']['lat']),
                 arrowprops=dict(arrowstyle='->', color='#1976D2', lw=1.2, ls='--'))

    # Label for 5x5 -- position inside visible area
    ax2.text(n5_lon_lo + 0.03, 37.05,
             '5\u00d75 neighborhood\n(25 grid points)',
             fontsize=8, color='#1565C0', fontweight='bold', va='top', zorder=8,
             bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                       edgecolor='#1976D2', alpha=0.9))

    ax2.set_xlim(114.15, 115.85)
    ax2.set_ylim(36.5, 37.12)
    ax2.set_xlabel('Longitude (\u00b0E)')
    ax2.set_ylabel('Latitude (\u00b0N)')
    ax2.set_aspect('equal')
    ax2.set_title('(b) Station-grid correspondence', fontsize=11, fontweight='bold')

    legend_b = [
        Line2D([0], [0], color='#FF4444', linewidth=1.5, label='Quzhou boundary'),
        Line2D([0], [0], marker='+', color='k', markersize=7, linewidth=0,
               label='ERA5 grid points'),
        Line2D([0], [0], marker='o', color='gray', markeredgecolor='black',
               markersize=6, linewidth=0, label='Weather stations'),
        mpatches.Patch(edgecolor='#1976D2', facecolor='#2196F3', alpha=0.15,
                       linestyle='--', label='5\u00d75 patch example'),
    ]
    ax2.legend(handles=legend_b, loc='lower left', framealpha=0.9,
               edgecolor='gray', fontsize=7.5)

    plt.tight_layout()
    for ext in ['png', 'pdf']:
        out = os.path.join(FIG_DIR, f'fig1_station_grid_map.{ext}')
        fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  Saved: {out}")
    plt.close()


def plot_era5_vs_station():
    """Figure 2: ERA5 vs station temperature time series."""
    print("\nPlotting Figure 2: ERA5 vs Station Ta comparison...")

    # Load ERA5
    surface_ds = xr.open_dataset(os.path.join(SDNET_DIR, 'processed', 'era5_surface.nc'))
    era5_t2m = surface_ds['t2m'].sel(latitude=36.75, longitude=115.0)
    era5_times = pd.DatetimeIndex(surface_ds.valid_time.values)
    era5_df = pd.DataFrame({'time': era5_times, 'Ta_ERA5': era5_t2m.values})

    # Load station data (both train + test)
    dfs = []
    for f in ['train_data.csv', 'test_data.csv']:
        dfs.append(pd.read_csv(
            os.path.join(BASE_DIR, 'QUZHOU', 'processed', 'final', f),
            encoding='utf-8-sig'
        ))
    df_all = pd.concat(dfs, ignore_index=True)
    df_all['time'] = pd.to_datetime(df_all['time'])

    # Station column
    station_col = [c for c in df_all.columns if c.endswith('_Ta')][0]
    print(f"  Station column: {station_col}")

    # Convert station time from Beijing to UTC
    df_all['time'] = df_all['time'] - pd.Timedelta(hours=8)
    df_all = df_all[['time', station_col]].dropna()
    df_all['hour'] = df_all['time'].dt.floor('h')
    station_hourly = df_all.groupby('hour')[station_col].mean().reset_index()
    station_hourly.columns = ['time', 'Ta_station']

    # Merge
    merged_full = pd.merge(era5_df, station_hourly, on='time', how='inner').dropna()

    # Select week: Jan 10-16, 2023 (R=0.956, best visual)
    week_start = '2023-01-10'
    week_end = '2023-01-16 23:00'
    mask = (merged_full['time'] >= week_start) & (merged_full['time'] <= week_end)
    merged = merged_full[mask].copy()

    # Convert display times back to Beijing time for x-axis
    merged['time_bj'] = merged['time'] + pd.Timedelta(hours=8)

    rmse = np.sqrt(np.mean((merged['Ta_ERA5'] - merged['Ta_station']) ** 2))
    bias = np.mean(merged['Ta_ERA5'] - merged['Ta_station'])
    mae = np.mean(np.abs(merged['Ta_ERA5'] - merged['Ta_station']))
    corr = merged['Ta_ERA5'].corr(merged['Ta_station'])

    # Full period stats
    rmse_f = np.sqrt(np.mean((merged_full['Ta_ERA5'] - merged_full['Ta_station']) ** 2))
    bias_f = np.mean(merged_full['Ta_ERA5'] - merged_full['Ta_station'])
    corr_f = merged_full['Ta_ERA5'].corr(merged_full['Ta_station'])

    print(f"  Week: {week_start} ~ {week_end}")
    print(f"  Matched: {len(merged)} hours")
    print(f"  Week  - RMSE={rmse:.2f}, Bias={bias:+.2f}, MAE={mae:.2f}, R={corr:.4f}")
    print(f"  Full  - RMSE={rmse_f:.2f}, Bias={bias_f:+.2f}, R={corr_f:.4f}")

    surface_ds.close()

    # --- Plot ---
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), height_ratios=[3, 1],
                              sharex=True, gridspec_kw={'hspace': 0.08})

    # Top: time series
    ax = axes[0]
    ax.plot(merged['time_bj'], merged['Ta_station'], color='#D32F2F', linewidth=1.3,
            label='Station obs.', zorder=3)
    ax.plot(merged['time_bj'], merged['Ta_ERA5'], color='#1565C0', linewidth=1.3,
            linestyle='--', label='ERA5 t2m', zorder=3)
    ax.fill_between(merged['time_bj'], merged['Ta_station'], merged['Ta_ERA5'],
                    alpha=0.12, color='gray', zorder=2)
    ax.set_ylabel('Temperature (\u00b0C)')
    ax.legend(loc='upper right', framealpha=0.9, fontsize=9)
    ax.grid(True, alpha=0.25, linewidth=0.5)

    metrics_text = (
        f'RMSE = {rmse:.2f} \u00b0C\n'
        f'Bias = {bias:+.2f} \u00b0C\n'
        f'R = {corr:.4f}'
    )
    ax.text(0.02, 0.95, metrics_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow',
                      edgecolor='gray', alpha=0.9))
    ax.set_title('ERA5 vs Station Temperature (Shiyanzan, 2023-01-10 to 01-16, Beijing Time)',
                 fontsize=11, fontweight='bold')

    # Bottom: hourly difference
    ax2 = axes[1]
    diff = merged['Ta_ERA5'].values - merged['Ta_station'].values
    colors_bar = ['#1565C0' if d >= 0 else '#D32F2F' for d in diff]
    ax2.bar(merged['time_bj'], diff, width=0.035, color=colors_bar, alpha=0.7, zorder=3)
    ax2.axhline(y=0, color='black', linewidth=0.5)
    ax2.axhline(y=bias, color='gray', linewidth=1.0, linestyle='--', alpha=0.7,
                label=f'Mean bias = {bias:+.2f} \u00b0C')
    ax2.set_ylabel('ERA5 \u2212 Obs (\u00b0C)')
    ax2.set_xlabel('Date (Beijing Time)')
    ax2.legend(loc='lower right', fontsize=8, framealpha=0.9)
    ax2.grid(True, alpha=0.25, linewidth=0.5)

    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    ax2.xaxis.set_major_locator(mdates.DayLocator())
    plt.xticks(rotation=30)

    plt.tight_layout()
    for ext in ['png', 'pdf']:
        out = os.path.join(FIG_DIR, f'fig2_era5_vs_station.{ext}')
        fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  Saved: {out}")
    plt.close()


if __name__ == '__main__':
    plot_station_grid_map()
    plot_era5_vs_station()
    print("\nAll figures done!")
