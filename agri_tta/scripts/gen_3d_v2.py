#!/usr/bin/env python3
"""3D地形图v2: 卫星纹理贴在改进率曲面上, 单一曲面+光照"""
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from mpl_toolkits.mplot3d import Axes3D
from PIL import Image
from scipy.interpolate import RBFInterpolator
import matplotlib.colors as mcolors
import os

FIG_DIR = '/home/deploy/weatherxrx/LargeMicro4090/figures'
CJK = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc', size=9)
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif'],'font.size':11})

STATIONS = {
    '实验站':(36.8675,115.0119),'王庄':(36.8633,115.0300),
    '育苗园':(36.8089,114.9983),'槐桥':(36.7628,115.0000),
    '南里岳':(36.7744,115.0072),'安寨':(36.6853,114.9581),
    '白寨':(36.7006,114.9203),'大河道':(36.6733,114.9278),
    '侯村':(36.6492,115.1078),'依庄':(36.6272,115.1553),
}
IMP = {'实验站':26,'王庄':30,'育苗园':42,'槐桥':37,'南里岳':46,
       '安寨':57,'白寨':26,'大河道':49,'侯村':37,'依庄':43}

lon_min, lon_max = 114.83, 115.27
lat_min, lat_max = 36.56, 36.94

print('Loading satellite...', flush=True)
sat_full = np.array(Image.open(f'{FIG_DIR}/basemap_satellite.png'))
step = 8
sat_small = sat_full[::step, ::step, :3].astype(float) / 255.0
ny, nx = sat_small.shape[:2]

grid_lon = np.linspace(lon_min, lon_max, nx)
grid_lat = np.linspace(lat_max, lat_min, ny)
X, Y = np.meshgrid(grid_lon, grid_lat)

print('Interpolating...', flush=True)
stn_names = list(STATIONS.keys())
stn_lons = np.array([STATIONS[s][1] for s in stn_names])
stn_lats = np.array([STATIONS[s][0] for s in stn_names])
stn_imps = np.array([IMP[s] for s in stn_names])

points = np.column_stack([stn_lons, stn_lats])
grid_pts = np.column_stack([X.ravel(), Y.ravel()])
rbf = RBFInterpolator(points, stn_imps, kernel='thin_plate_spline', smoothing=3.0)
Z = rbf(grid_pts).reshape(X.shape)
Z = np.clip(Z, 0, 65)

# 融合纹理: 卫星 + 改进率色调 + hillshade光照
cmap = plt.cm.RdYlGn
norm = plt.Normalize(0, 60)
imp_rgb = cmap(norm(Z))[:, :, :3]
blend = 0.5 * sat_small + 0.5 * imp_rgb
blend = np.clip(blend, 0, 1)

ls = mcolors.LightSource(azdeg=315, altdeg=35)
shade = ls.hillshade(Z, vert_exag=2.0, dx=1, dy=1)
for c in range(3):
    blend[:, :, c] = blend[:, :, c] * (0.3 + 0.7 * shade)
blend = np.clip(blend, 0, 1)

views = [
    (30, -55, 'v1', 'AgriTTA Improvement Terrain (Southwest)'),
    (40, -40, 'v2', 'AgriTTA Improvement Terrain (Bird-eye)'),
    (22, -120, 'v3', 'AgriTTA Improvement Terrain (Southeast)'),
]

for elev, azim, suffix, title in views:
    print(f'Rendering {suffix}...', flush=True)
    fig = plt.figure(figsize=(16, 11))
    ax = fig.add_subplot(111, projection='3d', computed_zorder=False)

    ax.plot_surface(X, Y, Z, facecolors=blend, shade=False,
                    rstride=1, cstride=1, zorder=0, antialiased=True)

    for i, stn in enumerate(stn_names):
        lon, lat, imp = stn_lons[i], stn_lats[i], stn_imps[i]
        ax.plot([lon, lon], [lat, lat], [0, imp],
                color='white', linewidth=1.5, alpha=0.9, zorder=10)
        ax.scatter([lon], [lat], [0], s=20, c='white', alpha=0.6, zorder=9)
        ax.scatter([lon], [lat], [imp], s=100, c=[cmap(norm(imp))],
                   edgecolors='white', linewidths=1.2, zorder=12, depthshade=False)
        ax.text(lon, lat, imp + 2.5, f'{stn}\n{imp}%',
                fontproperties=CJK, fontsize=8, ha='center', va='bottom',
                color='white', fontweight='bold', zorder=13,
                bbox=dict(boxstyle='round,pad=0.15', fc='black', ec='white',
                          alpha=0.75, lw=0.5))

    ax.set_xlabel('Longitude (°E)', fontsize=11, labelpad=12)
    ax.set_ylabel('Latitude (°N)', fontsize=11, labelpad=12)
    ax.set_zlabel('Improvement (%)', fontsize=11, labelpad=8)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_zlim(0, 65)
    ax.view_init(elev=elev, azim=azim)

    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('lightgray')
    ax.yaxis.pane.set_edgecolor('lightgray')
    ax.zaxis.pane.set_edgecolor('lightgray')
    ax.grid(True, alpha=0.3)

    sm = plt.cm.ScalarMappable(cmap='RdYlGn', norm=plt.Normalize(0, 60))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, shrink=0.4, pad=0.08, aspect=12, label='Improvement (%)')

    out = f'{FIG_DIR}/map_3d_{suffix}.png'
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  Saved: {out} ({os.path.getsize(out)//1024}KB)', flush=True)

print('Done!')
