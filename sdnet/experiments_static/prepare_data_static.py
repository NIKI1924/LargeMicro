"""
Generate augmented SDNet datasets with static spatial features.

Adds to the existing 53-channel ERA5 samples:
  - DEM:   SRTM 30m elevation averaged per ERA5 grid cell (1 channel)
  - Coord: normalized latitude and longitude per grid cell (2 channels)

Produces:
  samples_dem/    -> 54 channels (53 ERA5 + 1 DEM)
  samples_coord/  -> 55 channels (53 ERA5 + 2 coord)
  samples_static/ -> 56 channels (53 ERA5 + 1 DEM + 2 coord)
"""

import os
import sys
import json
import gzip
import time
import numpy as np

# ============================================================
# Configuration
# ============================================================
BASE_DIR = "/mnt/a/xrx/SDNet"
ORIGINAL_SAMPLES = os.path.join(BASE_DIR, "samples")
EXP_DIR = os.path.join(BASE_DIR, "experiments_static")
DEM_DIR = os.path.join(EXP_DIR, "data", "dem")
OUT_DEM = os.path.join(EXP_DIR, "data", "samples_dem")
OUT_COORD = os.path.join(EXP_DIR, "data", "samples_coord")
OUT_STATIC = os.path.join(EXP_DIR, "data", "samples_static")

for d in [DEM_DIR, OUT_DEM, OUT_COORD, OUT_STATIC]:
    os.makedirs(d, exist_ok=True)

# ERA5 grid (reconstructed from prepare_data.py)
ERA5_LATS = np.array([37.5, 37.25, 37.0, 36.75, 36.5, 36.25, 36.0])   # descending
ERA5_LONS = np.array([114.25, 114.5, 114.75, 115.0, 115.25, 115.5, 115.75])  # ascending
NEIGHBOR_SIZE = 5

STATIONS = {
    "\u5b9e\u9a8c\u7ad9": {"lat": 36.8675, "lon": 115.0119},
    "\u738b\u5e84":       {"lat": 36.8633, "lon": 115.0300},
    "\u80b2\u82d7\u56ed": {"lat": 36.8089, "lon": 114.9983},
    "\u69d0\u6865":       {"lat": 36.7628, "lon": 115.0000},
    "\u5357\u91cc\u5cb3": {"lat": 36.7744, "lon": 115.0072},
    "\u5b89\u5be8":       {"lat": 36.6853, "lon": 114.9581},
    "\u767d\u5be8":       {"lat": 36.7006, "lon": 114.9203},
    "\u5927\u6cb3\u9053": {"lat": 36.6733, "lon": 114.9278},
    "\u4faf\u6751":       {"lat": 36.6492, "lon": 115.1078},
    "\u4f9d\u5e84":       {"lat": 36.6272, "lon": 115.1553},
}
STATION_NAMES = list(STATIONS.keys())


# ============================================================
# SRTM DEM Download & Read
# ============================================================
def download_srtm():
    """Download SRTM HGT tiles for the study area."""
    import requests

    tiles = ["N36E114", "N36E115"]
    base_url = "https://elevation-tiles-prod.s3.amazonaws.com/skadi"

    paths = []
    for tile in tiles:
        hgt_path = os.path.join(DEM_DIR, f"{tile}.hgt")
        if os.path.exists(hgt_path):
            print(f"  {tile}.hgt already exists")
            paths.append(hgt_path)
            continue

        lat_dir = tile[:3]
        url = f"{base_url}/{lat_dir}/{tile}.hgt.gz"
        gz_path = hgt_path + ".gz"

        print(f"  Downloading {url} ...")
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        with open(gz_path, "wb") as f:
            f.write(resp.content)

        with gzip.open(gz_path, "rb") as gz:
            with open(hgt_path, "wb") as out:
                out.write(gz.read())
        os.remove(gz_path)
        size_mb = os.path.getsize(hgt_path) / 1024 / 1024
        print(f"  Saved {tile}.hgt ({size_mb:.1f} MB)")
        paths.append(hgt_path)

    return paths


def read_hgt(path):
    """Read SRTM HGT file as numpy array."""
    tile_name = os.path.splitext(os.path.basename(path))[0]
    lat = int(tile_name[1:3])
    lon = int(tile_name[4:7])
    if tile_name[0] == "S":
        lat = -lat
    if tile_name[3] == "W":
        lon = -lon

    with open(path, "rb") as f:
        raw = f.read()

    size = len(raw)
    if size == 3601 * 3601 * 2:
        n = 3601
    elif size == 1201 * 1201 * 2:
        n = 1201
    else:
        raise ValueError(f"Unknown HGT file size: {size}")

    dem = np.frombuffer(raw, dtype=">i2").reshape(n, n).astype(np.float32)
    dem[dem == -32768] = np.nan
    res = 1.0 / (n - 1)
    return dem, lat, lon, res, n


def get_elevation_at(lat, lon, dem_tiles):
    """Get elevation at a single point from DEM tiles."""
    for dem, lat0, lon0, res, n in dem_tiles:
        if lat0 <= lat <= lat0 + 1 and lon0 <= lon <= lon0 + 1:
            row = int((lat0 + 1 - lat) / res)
            col = int((lon - lon0) / res)
            row = np.clip(row, 0, n - 1)
            col = np.clip(col, 0, n - 1)
            val = dem[row, col]
            return float(val) if not np.isnan(val) else 0.0
    return 0.0


def get_mean_elevation(lat, lon, dem_tiles, cell_size=0.25):
    """Get mean elevation within an ERA5 grid cell."""
    half = cell_size / 2
    elevs = []
    for dlat in np.linspace(-half, half, 5):
        for dlon in np.linspace(-half, half, 5):
            elevs.append(get_elevation_at(lat + dlat, lon + dlon, dem_tiles))
    return float(np.nanmean(elevs))


# ============================================================
# Station Grid Mapping
# ============================================================
def compute_station_grid_mapping():
    """Compute 5x5 ERA5 grid mapping for each station."""
    mapping = {}
    half = NEIGHBOR_SIZE // 2

    for name, coords in STATIONS.items():
        slat, slon = coords["lat"], coords["lon"]
        lat_idx = int(np.argmin(np.abs(ERA5_LATS - slat)))
        lon_idx = int(np.argmin(np.abs(ERA5_LONS - slon)))

        r0 = max(0, lat_idx - half)
        r1 = min(len(ERA5_LATS), lat_idx + half + 1)
        c0 = max(0, lon_idx - half)
        c1 = min(len(ERA5_LONS), lon_idx + half + 1)

        mapping[name] = {
            "lat_idx": lat_idx, "lon_idx": lon_idx,
            "row_slice": (r0, r1), "col_slice": (c0, c1),
            "grid_lats": ERA5_LATS[r0:r1],
            "grid_lons": ERA5_LONS[c0:c1],
        }
        print(f"  {name}: grid({lat_idx},{lon_idx}) "
              f"rows[{r0}:{r1}] cols[{c0}:{c1}] size={r1 - r0}x{c1 - c0}")

    return mapping


def build_static_patches(mapping, dem_tiles):
    """Build DEM and coordinate patches for each station."""
    patches = {}

    for name, info in mapping.items():
        lats = info["grid_lats"]
        lons = info["grid_lons"]
        h, w = len(lats), len(lons)

        dem_patch = np.zeros((NEIGHBOR_SIZE, NEIGHBOR_SIZE), dtype=np.float32)
        lat_patch = np.zeros((NEIGHBOR_SIZE, NEIGHBOR_SIZE), dtype=np.float32)
        lon_patch = np.zeros((NEIGHBOR_SIZE, NEIGHBOR_SIZE), dtype=np.float32)

        pad_r = (NEIGHBOR_SIZE - h) // 2
        pad_c = (NEIGHBOR_SIZE - w) // 2

        for i, lat in enumerate(lats):
            for j, lon in enumerate(lons):
                dem_patch[pad_r + i, pad_c + j] = get_mean_elevation(
                    lat, lon, dem_tiles)
                lat_patch[pad_r + i, pad_c + j] = lat
                lon_patch[pad_r + i, pad_c + j] = lon

        patches[name] = {"dem": dem_patch, "lat": lat_patch, "lon": lon_patch}
        print(f"  {name}: DEM [{dem_patch.min():.0f}, {dem_patch.max():.0f}]m")

    return patches


# ============================================================
# Augment & Save
# ============================================================
def augment_and_save(patches):
    """Add static features to existing normalized samples."""

    # Normalization stats from training set
    print("\nComputing normalization stats from training set...")
    train_data = np.load(os.path.join(ORIGINAL_SAMPLES, "train_samples.npz"),
                         allow_pickle=True)
    train_sids = train_data["station_ids"]
    n_train = len(train_sids)

    dem_all, lat_all, lon_all = [], [], []
    for i in range(n_train):
        p = patches[train_sids[i]]
        dem_all.append(p["dem"])
        lat_all.append(p["lat"])
        lon_all.append(p["lon"])

    stats = {
        "dem": {"mean": float(np.mean(dem_all)), "std": max(float(np.std(dem_all)), 1e-8)},
        "lat": {"mean": float(np.mean(lat_all)), "std": max(float(np.std(lat_all)), 1e-8)},
        "lon": {"mean": float(np.mean(lon_all)), "std": max(float(np.std(lon_all)), 1e-8)},
    }

    print(f"  DEM: mean={stats['dem']['mean']:.1f}m, std={stats['dem']['std']:.1f}m")
    print(f"  Lat: mean={stats['lat']['mean']:.4f}, std={stats['lat']['std']:.4f}")
    print(f"  Lon: mean={stats['lon']['mean']:.4f}, std={stats['lon']['std']:.4f}")

    stats_path = os.path.join(EXP_DIR, "data", "static_norm_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Saved: {stats_path}")

    # Process each split
    for split in ["train", "val", "test"]:
        print(f"\nProcessing {split}...")
        data = np.load(os.path.join(ORIGINAL_SAMPLES, f"{split}_samples.npz"),
                       allow_pickle=True)
        X = data["X"]               # (N, 5, 5, 53) channels-last
        station_ids = data["station_ids"]
        N = len(X)

        dem_ch = np.zeros((N, 5, 5, 1), dtype=np.float32)
        lat_ch = np.zeros((N, 5, 5, 1), dtype=np.float32)
        lon_ch = np.zeros((N, 5, 5, 1), dtype=np.float32)

        for i in range(N):
            p = patches[station_ids[i]]
            dem_ch[i, :, :, 0] = (p["dem"] - stats["dem"]["mean"]) / stats["dem"]["std"]
            lat_ch[i, :, :, 0] = (p["lat"] - stats["lat"]["mean"]) / stats["lat"]["std"]
            lon_ch[i, :, :, 0] = (p["lon"] - stats["lon"]["mean"]) / stats["lon"]["std"]

        common = {k: data[k] for k in data.files if k != "X"}

        # 54ch: +DEM
        X_dem = np.concatenate([X, dem_ch], axis=3)
        np.savez_compressed(os.path.join(OUT_DEM, f"{split}_samples.npz"),
                            X=X_dem, **common)
        print(f"  -> samples_dem/{split}_samples.npz  shape={X_dem.shape}")

        # 55ch: +coord
        X_coord = np.concatenate([X, lat_ch, lon_ch], axis=3)
        np.savez_compressed(os.path.join(OUT_COORD, f"{split}_samples.npz"),
                            X=X_coord, **common)
        print(f"  -> samples_coord/{split}_samples.npz shape={X_coord.shape}")

        # 56ch: +DEM+coord
        X_static = np.concatenate([X, dem_ch, lat_ch, lon_ch], axis=3)
        np.savez_compressed(os.path.join(OUT_STATIC, f"{split}_samples.npz"),
                            X=X_static, **common)
        print(f"  -> samples_static/{split}_samples.npz shape={X_static.shape}")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    t0 = time.time()
    print("=" * 60)
    print("SDNet Static Feature Augmentation")
    print("=" * 60)

    print("\n[1/4] Downloading SRTM DEM...")
    hgt_paths = download_srtm()

    print("\n[2/4] Loading DEM tiles...")
    dem_tiles = [read_hgt(p) for p in hgt_paths]
    for dem, lat0, lon0, res, n in dem_tiles:
        print(f"  Tile N{lat0}E{lon0}: {n}x{n}, res={res:.6f} deg")

    print("\n[3/4] Computing station grid mapping...")
    mapping = compute_station_grid_mapping()
    print("\n  Building static patches...")
    patches = build_static_patches(mapping, dem_tiles)

    print("\n[4/4] Augmenting samples...")
    augment_and_save(patches)

    elapsed = time.time() - t0
    print(f"\nDone! Total time: {elapsed:.1f}s")
