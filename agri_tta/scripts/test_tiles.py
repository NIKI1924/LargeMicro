#!/usr/bin/env python3
"""Test multiple tile sources for Quzhou map"""
import cartopy.io.img_tiles as cimgt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import time, os

FIG_DIR = '/home/deploy/weatherxrx/LargeMicro4090/figures'
CJK = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc', size=8)

STATIONS = {
    '实验站': (36.8675, 115.0119), '王庄': (36.8633, 115.0300),
    '育苗园': (36.8089, 114.9983), '槐桥': (36.7628, 115.0000),
    '南里岳': (36.7744, 115.0072), '安寨': (36.6853, 114.9581),
    '白寨': (36.7006, 114.9203), '大河道': (36.6733, 114.9278),
    '侯村': (36.6492, 115.1078), '依庄': (36.6272, 115.1553),
}
OFFSETS = {
    '实验站': (0.012, 0.006), '王庄': (0.012, -0.015),
    '育苗园': (-0.06, 0.006), '槐桥': (0.012, 0.006),
    '南里岳': (-0.06, -0.010), '安寨': (-0.06, 0.006),
    '白寨': (-0.06, -0.012), '大河道': (0.012, 0.006),
    '侯村': (0.012, -0.012), '依庄': (0.012, 0.006),
}

# Fake improvement data for coloring
IMP = {'实验站':26,'王庄':30,'育苗园':42,'槐桥':37,'南里岳':46,
       '安寨':57,'白寨':26,'大河道':49,'侯村':37,'依庄':43}

def plot_with_stations(ax, title_text):
    """Add stations, labels, colorbar to a map ax"""
    lons = [STATIONS[s][1] for s in STATIONS]
    lats = [STATIONS[s][0] for s in STATIONS]
    vals = [IMP[s] for s in STATIONS]
    sizes = [80 + v*4 for v in vals]

    sc = ax.scatter(lons, lats, s=sizes, c=vals, cmap='RdYlGn',
                    edgecolors='black', linewidths=0.8, alpha=0.85,
                    zorder=5, transform=ccrs.PlateCarree(), vmin=0, vmax=60)
    plt.colorbar(sc, ax=ax, shrink=0.7, pad=0.03, label='Improvement (%)')

    for stn in STATIONS:
        lat, lon = STATIONS[stn]
        dx, dy = OFFSETS[stn]
        ax.text(lon+dx, lat+dy, f'{stn} ({IMP[stn]}%)',
                fontproperties=CJK, fontsize=7,
                transform=ccrs.PlateCarree(), zorder=6,
                bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='#aaa', alpha=0.85, lw=0.3))
    ax.set_title(title_text, fontsize=12, fontweight='bold', pad=8)


EXTENT = [114.85, 115.25, 36.58, 36.92]

tiles_config = [
    ('1_OSM', lambda: cimgt.OSM(), 12),
    ('2_GoogleSat', lambda: cimgt.GoogleTiles(style='satellite'), 12),
    ('3_GoogleStreet', lambda: cimgt.GoogleTiles(style='street'), 12),
    ('4_GoogleTerrain', lambda: cimgt.GoogleTiles(style='terrain'), 12),
    ('5_CleanWhite', None, None),  # No tiles, just shapefile
    ('6_OSM_zoom13', lambda: cimgt.OSM(), 13),
    ('7_GoogleSat_zoom13', lambda: cimgt.GoogleTiles(style='satellite'), 13),
]

for name, tile_fn, zoom in tiles_config:
    t0 = time.time()
    try:
        if tile_fn is not None:
            tile = tile_fn()
            fig, ax = plt.subplots(figsize=(10, 8), subplot_kw={'projection': tile.crs})
            ax.set_extent(EXTENT)
            ax.add_image(tile, zoom)
        else:
            # Clean white background with shapefile features
            fig, ax = plt.subplots(figsize=(10, 8), subplot_kw={'projection': ccrs.PlateCarree()})
            ax.set_extent(EXTENT, crs=ccrs.PlateCarree())
            ax.add_feature(cfeature.LAND.with_scale('10m'), facecolor='#fafaf5')
            ax.add_feature(cfeature.OCEAN.with_scale('10m'), facecolor='#e8f0f8')
            ax.add_feature(cfeature.BORDERS.with_scale('10m'), linewidth=1.0, edgecolor='#444444')
            ax.add_feature(cfeature.RIVERS.with_scale('10m'), linewidth=0.8, edgecolor='#3377aa')
            ax.add_feature(cfeature.NaturalEarthFeature(
                'cultural', 'admin_1_states_provinces_lines', '10m',
                edgecolor='#777777', facecolor='none', linewidth=0.8))
            ax.add_feature(cfeature.NaturalEarthFeature(
                'cultural', 'roads', '10m',
                edgecolor='#bbbbbb', facecolor='none', linewidth=0.3))
            gl = ax.gridlines(draw_labels=True, linewidth=0.3, color='gray', alpha=0.4, linestyle='--')
            gl.top_labels = False; gl.right_labels = False

        plot_with_stations(ax, f'Tile: {name}')

        out = os.path.join(FIG_DIR, f'tile_{name}.png')
        fig.savefig(out, dpi=200, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        elapsed = time.time() - t0
        sz = os.path.getsize(out)
        print(f'{name}: OK ({elapsed:.1f}s, {sz//1024}KB)', flush=True)
    except Exception as e:
        plt.close('all')
        print(f'{name}: FAILED - {e}', flush=True)

print('All done!', flush=True)
