"""
下载曲周县DEM数据（SRTM 30m）并提取站点高程
数据源：AWS S3 elevation tiles (Mapzen/Tilezen)
"""

import os
import gzip
import struct
import numpy as np
import requests
import rasterio
from rasterio.transform import from_bounds
from rasterio.merge import merge
from scipy.ndimage import sobel
import pandas as pd

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# 研究区域范围
BOUNDS = {
    'west': 114.7,
    'south': 36.5,
    'east': 115.5,
    'north': 37.0
}

# 站点坐标 (lat, lon)
STATIONS = {
    '实验站': (36.8153, 114.9725),
    '王庄': (36.8047, 114.9761),
    '育苗园': (36.8100, 114.9628),
    '槐桥': (36.7683, 114.9686),
    '南里岳': (36.7806, 114.9700),
    '安寨': (36.8575, 114.9853),
    '白寨': (36.8306, 114.9386),
    '大河道': (36.8397, 114.9958),
    '侯村': (36.7931, 115.0114),
    '依庄': (36.8712, 115.1807),
}


def download_srtm_tiles():
    """从AWS下载SRTM HGT瓦片"""
    tiles = ['N36E114', 'N36E115']
    base_url = 'https://elevation-tiles-prod.s3.amazonaws.com/skadi'

    paths = []
    for tile in tiles:
        lat_dir = tile[:3]
        url = f"{base_url}/{lat_dir}/{tile}.hgt.gz"
        gz_path = os.path.join(OUTPUT_DIR, f"{tile}.hgt.gz")
        hgt_path = os.path.join(OUTPUT_DIR, f"{tile}.hgt")

        if os.path.exists(hgt_path):
            print(f"  {tile}.hgt already exists, skipping download")
            paths.append(hgt_path)
            continue

        print(f"  Downloading {tile} from {url} ...")
        response = requests.get(url, timeout=120)
        response.raise_for_status()

        with open(gz_path, 'wb') as f:
            f.write(response.content)
        print(f"  Downloaded {len(response.content) / 1024 / 1024:.1f} MB")

        # 解压
        with gzip.open(gz_path, 'rb') as gz:
            with open(hgt_path, 'wb') as out:
                out.write(gz.read())
        os.remove(gz_path)
        print(f"  Decompressed to {tile}.hgt")

        paths.append(hgt_path)

    return paths


def hgt_to_geotiff(hgt_path):
    """将HGT文件转为GeoTIFF"""
    tile_name = os.path.splitext(os.path.basename(hgt_path))[0]
    tif_path = os.path.join(OUTPUT_DIR, f"{tile_name}.tif")

    if os.path.exists(tif_path):
        print(f"  {tile_name}.tif already exists")
        return tif_path

    # 解析瓦片名获取坐标
    lat = int(tile_name[1:3])
    lon = int(tile_name[4:7])
    if tile_name[0] == 'S':
        lat = -lat
    if tile_name[3] == 'W':
        lon = -lon

    # SRTM1 (30m): 3601x3601 pixels per tile
    with open(hgt_path, 'rb') as f:
        data = f.read()

    n_pixels = 3601  # SRTM1
    expected_size = n_pixels * n_pixels * 2
    if len(data) != expected_size:
        n_pixels = 1201  # SRTM3
        print(f"  Using SRTM3 resolution (90m)")

    # Big-endian signed 16-bit integers
    dem = np.frombuffer(data, dtype='>i2').reshape(n_pixels, n_pixels).astype(np.float32)

    # 无效值处理
    dem[dem == -32768] = np.nan

    # 创建GeoTIFF
    transform = from_bounds(lon, lat, lon + 1, lat + 1, n_pixels, n_pixels)

    profile = {
        'driver': 'GTiff',
        'dtype': 'float32',
        'width': n_pixels,
        'height': n_pixels,
        'count': 1,
        'crs': 'EPSG:4326',
        'transform': transform,
        'nodata': np.nan,
        'compress': 'lzw',
    }

    with rasterio.open(tif_path, 'w', **profile) as dst:
        dst.write(dem, 1)

    print(f"  Converted to {tile_name}.tif ({n_pixels}x{n_pixels})")
    return tif_path


def merge_and_clip(tif_paths):
    """合并瓦片并裁剪到研究区域"""
    output_path = os.path.join(OUTPUT_DIR, 'quzhou_dem_30m.tif')

    # 打开所有瓦片
    datasets = [rasterio.open(p) for p in tif_paths]

    # 合并
    merged, merged_transform = merge(datasets)

    for ds in datasets:
        ds.close()

    # 裁剪到研究区域
    src_profile = datasets[0].profile.copy()

    # 计算裁剪范围的像素坐标
    ref = rasterio.open(tif_paths[0])
    res = ref.res[0]  # 像素分辨率
    ref.close()

    # 从合并结果中裁剪
    west, south, east, north = BOUNDS['west'], BOUNDS['south'], BOUNDS['east'], BOUNDS['north']

    col_start = int((west - merged_transform[2]) / merged_transform[0])
    col_end = int((east - merged_transform[2]) / merged_transform[0])
    row_start = int((north - merged_transform[5]) / merged_transform[4])
    row_end = int((south - merged_transform[5]) / merged_transform[4])

    clipped = merged[0, row_start:row_end, col_start:col_end]

    clip_transform = from_bounds(west, south, east, north,
                                  col_end - col_start, row_end - row_start)

    profile = {
        'driver': 'GTiff',
        'dtype': 'float32',
        'width': col_end - col_start,
        'height': row_end - row_start,
        'count': 1,
        'crs': 'EPSG:4326',
        'transform': clip_transform,
        'nodata': np.nan,
        'compress': 'lzw',
    }

    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(clipped, 1)

    print(f"  Merged & clipped DEM: {clipped.shape}, saved to {output_path}")
    return output_path


def extract_station_elevation(dem_path):
    """提取每站高程"""
    with rasterio.open(dem_path) as src:
        dem_data = src.read(1)
        results = {}
        for name, (lat, lon) in STATIONS.items():
            row, col = src.index(lon, lat)
            # 边界检查
            row = max(0, min(row, dem_data.shape[0] - 1))
            col = max(0, min(col, dem_data.shape[1] - 1))
            elevation = dem_data[row, col]
            results[name] = {
                'lat': lat,
                'lon': lon,
                'elevation_m': round(float(elevation), 1)
            }

    df = pd.DataFrame(results).T
    df.index.name = 'station'
    csv_path = os.path.join(OUTPUT_DIR, 'station_elevations.csv')
    df.to_csv(csv_path)
    print(f"\n站点高程:")
    print(df.to_string())
    print(f"\n  Saved to {csv_path}")
    return df


def compute_terrain_features(dem_path):
    """计算坡度和坡向"""
    with rasterio.open(dem_path) as src:
        dem = src.read(1).astype(float)
        transform = src.transform
        profile = src.profile.copy()

    # 像素尺寸（度 -> 近似米）
    lat_center = (BOUNDS['north'] + BOUNDS['south']) / 2
    dx_m = transform[0] * 111320 * np.cos(np.radians(lat_center))  # 经度方向
    dy_m = abs(transform[4]) * 110540  # 纬度方向

    # Sobel梯度
    dzdx = sobel(dem, axis=1) / (8 * dx_m)
    dzdy = sobel(dem, axis=0) / (8 * dy_m)

    # 坡度（度）
    slope = np.degrees(np.arctan(np.sqrt(dzdx**2 + dzdy**2)))

    # 坡向（度，北=0，顺时针）
    aspect = np.degrees(np.arctan2(-dzdy, dzdx))
    aspect = 90 - aspect  # 转为地理方位角
    aspect = np.where(aspect < 0, aspect + 360, aspect)
    aspect = np.where(aspect >= 360, aspect - 360, aspect)

    # 保存坡度
    slope_path = dem_path.replace('.tif', '_slope.tif')
    with rasterio.open(slope_path, 'w', **profile) as dst:
        dst.write(slope.astype(np.float32), 1)

    # 保存坡向
    aspect_path = dem_path.replace('.tif', '_aspect.tif')
    with rasterio.open(aspect_path, 'w', **profile) as dst:
        dst.write(aspect.astype(np.float32), 1)

    print(f"\n地形特征:")
    print(f"  坡度范围: {np.nanmin(slope):.2f}° ~ {np.nanmax(slope):.2f}°")
    print(f"  坡向范围: {np.nanmin(aspect):.2f}° ~ {np.nanmax(aspect):.2f}°")
    print(f"  Saved slope to {slope_path}")
    print(f"  Saved aspect to {aspect_path}")


def main():
    print("=" * 60)
    print("曲周县DEM数据下载与处理")
    print("=" * 60)

    # Step 1: 下载SRTM瓦片
    print("\n[1/4] 下载SRTM瓦片...")
    hgt_paths = download_srtm_tiles()

    # Step 2: 转GeoTIFF
    print("\n[2/4] 转换为GeoTIFF...")
    tif_paths = [hgt_to_geotiff(p) for p in hgt_paths]

    # Step 3: 合并裁剪
    print("\n[3/4] 合并并裁剪到研究区域...")
    dem_path = merge_and_clip(tif_paths)

    # Step 4: 提取高程 + 计算地形特征
    print("\n[4/4] 提取站点高程 & 计算地形特征...")
    extract_station_elevation(dem_path)
    compute_terrain_features(dem_path)

    # 清理中间文件
    for p in hgt_paths:
        if os.path.exists(p):
            os.remove(p)
    for p in tif_paths:
        if os.path.exists(p):
            os.remove(p)

    print("\n" + "=" * 60)
    print("完成！输出文件：")
    for f in os.listdir(OUTPUT_DIR):
        if f.endswith(('.tif', '.csv')):
            fpath = os.path.join(OUTPUT_DIR, f)
            size = os.path.getsize(fpath) / 1024
            print(f"  {f} ({size:.0f} KB)")
    print("=" * 60)


if __name__ == '__main__':
    main()
