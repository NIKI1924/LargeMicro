#!/usr/bin/env python3
"""
3D数据地形图: 改进率空间插值成曲面 + 卫星底图纹理
多视角输出供挑选
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from mpl_toolkits.mplot3d import Axes3D
from PIL import Image
from scipy.interpolate import RBFInterpolator
import os

FIG_DIR = '/home/deploy/weatherxrx/LargeMicro4090/figures'
CJK = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc', size=9)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif'], 'font.size': 11})

STATIONS = {
    '实验站': (36.8675, 115.0119), '王庄': (36.8633, 115.0300),
    '育苗园': (36.8089, 114.9983), '槐桥': (36.7628, 115.0000),
    '南里岳': (36.7744, 115.0072), '安寨': (36.6853, 114.9581),
    '白寨': (36.7006, 114.9203), '大河道': (36.6733, 114.9278),
    '侯村': (36.6492, 115.1078), '依庄': (36.6272, 115.1553),
}
IMP = {'实验站': 26, '王庄': 30, '育苗园': 42, '槐桥': 37, '南里岳': 46,
       '安寨': 57, '白寨': 26, '大河道': 49, '侯村': 37, '依庄': 43}

# 经纬度范围
lon_min, lon_max = 114.83, 115.27
lat_min, lat_max = 36.56, 36.94

# 加载卫星底图并降采样
print('Loading satellite image...', flush=True)
sat_full = np.array(Image.open(os.path.join(FIG_DIR, 'basemap_satellite.png')))
step = 6  # 降采样倍率
sat_small = sat_full[::step, ::step, :3].astype(float) / 255.0

# 站点数据
stn_names = list(STATIONS.keys())
stn_lons = np.array([STATIONS[s][1] for s in stn_names])
stn_lats = np.array([STATIONS[s][0] for s in stn_names])
stn_imps = np.array([IMP[s] for s in stn_names])

# RBF空间插值: 从10个站点的改进率插值到整个网格
print('Interpolating improvement surface...', flush=True)
ny, nx = sat_small.shape[:2]
grid_lon = np.linspace(lon_min, lon_max, nx)
grid_lat = np.linspace(lat_max, lat_min, ny)  # 图像y轴反转
GLon, GLat = np.meshgrid(grid_lon, grid_lat)

# 用RBF插值
points = np.column_stack([stn_lons, stn_lats])
grid_points = np.column_stack([GLon.ravel(), GLat.ravel()])
rbf = RBFInterpolator(points, stn_imps, kernel='thin_plate_spline', smoothing=2.0)
Z_flat = rbf(grid_points)
Z = Z_flat.reshape(GLon.shape)

# 裁剪到合理范围
Z = np.clip(Z, 0, 65)

# 为了视觉效果, 将z值缩放 (不要太扁也不要太尖)
Z_scaled = Z * 0.003  # 缩放因子, 让地形有适度起伏

# 底图铺在z=0 (作为参照平面)
Z_base = np.zeros_like(GLon)


def render_view(elev, azim, suffix, title):
    """渲染一个视角"""
    print(f'  Rendering {suffix} (elev={elev}, azim={azim})...', flush=True)

    fig = plt.figure(figsize=(16, 12))
    ax = fig.add_subplot(111, projection='3d')

    # 1. 铺卫星底图在z=0平面
    ax.plot_surface(GLon, GLat, Z_base, facecolors=sat_small,
                    shade=False, rstride=1, cstride=1, alpha=0.6, zorder=0)

    # 2. 改进率地形曲面 (半透明, 颜色=改进率)
    norm = plt.Normalize(0, 60)
    cmap = plt.cm.RdYlGn
    colors_surface = cmap(norm(Z))
    # 降低alpha让底图隐约可见
    colors_surface[..., 3] = 0.7
    ax.plot_surface(GLon, GLat, Z_scaled, facecolors=colors_surface,
                    shade=True, rstride=1, cstride=1, zorder=5,
                    lightsource=matplotlib.colors.LightSource(azdeg=315, altdeg=45))

    # 3. 站点标记: 竖线从底面到曲面 + 顶部散点
    for i, stn in enumerate(stn_names):
        lon, lat, imp = stn_lons[i], stn_lats[i], stn_imps[i]
        z_top = imp * 0.003

        # 竖线
        ax.plot([lon, lon], [lat, lat], [0, z_top],
                color='black', linewidth=1.2, alpha=0.7, zorder=8)

        # 顶部散点
        color = cmap(norm(imp))
        ax.scatter([lon], [lat], [z_top], s=120, c=[color],
                   edgecolors='white', linewidths=1.0, zorder=10, depthshade=False)

        # 标注
        ax.text(lon, lat, z_top + 0.008, f'{stn}\n{imp}%',
                fontproperties=CJK, fontsize=8, ha='center', va='bottom',
                zorder=11, bbox=dict(boxstyle='round,pad=0.1', fc='white',
                                     ec='gray', alpha=0.85, lw=0.3))

    ax.set_xlabel('Longitude (°E)', fontsize=11, labelpad=12)
    ax.set_ylabel('Latitude (°N)', fontsize=11, labelpad=12)
    ax.set_zlabel('Improvement (%)', fontsize=11, labelpad=10)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_zlim(0, Z_scaled.max() * 1.3)

    # z轴刻度转回百分比
    z_ticks = ax.get_zticks()
    ax.set_zticklabels([f'{t/0.003:.0f}%' for t in z_ticks])

    ax.view_init(elev=elev, azim=azim)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap='RdYlGn', norm=plt.Normalize(0, 60))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.45, pad=0.1, aspect=15)
    cbar.set_label('AgriTTA Improvement (%)', fontsize=10)

    out = os.path.join(FIG_DIR, f'map_3d_{suffix}.png')
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  Saved: {out} ({os.path.getsize(out)//1024}KB)', flush=True)


# 多视角输出
views = [
    (30, -60, 'angle1', '3D Improvement Terrain (View 1: Southwest)'),
    (45, -45, 'angle2', '3D Improvement Terrain (View 2: Bird-eye SW)'),
    (25, -120, 'angle3', '3D Improvement Terrain (View 3: Southeast)'),
    (55, -90, 'angle4', '3D Improvement Terrain (View 4: Top-down South)'),
    (20, -30, 'angle5', '3D Improvement Terrain (View 5: Low angle)'),
]

for elev, azim, suffix, title in views:
    render_view(elev, azim, suffix, title)

print('All 3D maps done!', flush=True)
