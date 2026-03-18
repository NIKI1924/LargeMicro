"""
SDNet Training Data Preparation
ERA5 (0.25°) -> Station-scale downscaling data pipeline.

Steps:
  1. Merge ERA5 nc files (surface + pressure), crop time
  2. Align station data from 30-min to hourly
  3. Station-ERA5 grid mapping (5x5 neighborhood)
  4. Build training samples
  5. Normalize and split (train/val/test)
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from datetime import datetime

warnings.filterwarnings('ignore')

# ============================================================
# Configuration
# ============================================================
BASE_DIR = r'F:\LargeMicroDATA'
ERA5_DIR = os.path.join(BASE_DIR, 'ERA5', 'raw_v2')
STATION_DIR = os.path.join(BASE_DIR, 'QUZHOU', 'processed', 'final')
OUT_DIR = os.path.join(BASE_DIR, 'SDNet')
PROCESSED_DIR = os.path.join(OUT_DIR, 'processed')
SAMPLES_DIR = os.path.join(OUT_DIR, 'samples')
NORM_DIR = os.path.join(OUT_DIR, 'normalization')

for d in [PROCESSED_DIR, SAMPLES_DIR, NORM_DIR]:
    os.makedirs(d, exist_ok=True)

# Time range
TIME_START = '2021-05-01T00:00'
TIME_END = '2023-08-31T23:00'
YEARS = [2021, 2022, 2023]

# ERA5 variable definitions
SURFACE_VARS = {
    '10m_u_component_of_wind': 'u10',
    '10m_v_component_of_wind': 'v10',
    '2m_temperature': 't2m',
    '2m_dewpoint_temperature': 'd2m',
    'mean_sea_level_pressure': 'msl',
    'surface_pressure': 'sp',
    'soil_temperature_level_1': 'stl1',
    'volumetric_soil_water_layer_1': 'swvl1',
    'surface_solar_radiation_downwards': 'ssrd',
    'surface_thermal_radiation_downwards': 'strd',
    'total_precipitation': 'tp',
}

PRESSURE_VARS = {
    'geopotential': 'z',
    'relative_humidity': 'r',
    'specific_humidity': 'q',
    'temperature': 't',
    'u_component_of_wind': 'u',
    'v_component_of_wind': 'v',
}

PRESSURE_LEVELS = [200, 300, 500, 700, 850, 925, 1000]

# Station info
STATIONS = {
    '实验站': {'lat': 36.8675, 'lon': 115.0119},
    '王庄':   {'lat': 36.8633, 'lon': 115.0300},
    '育苗园': {'lat': 36.8089, 'lon': 114.9983},
    '槐桥':   {'lat': 36.7628, 'lon': 115.0000},
    '南里岳': {'lat': 36.7744, 'lon': 115.0072},
    '安寨':   {'lat': 36.6853, 'lon': 114.9581},
    '白寨':   {'lat': 36.7006, 'lon': 114.9203},
    '大河道': {'lat': 36.6733, 'lon': 114.9278},
    '侯村':   {'lat': 36.6492, 'lon': 115.1078},
    '依庄':   {'lat': 36.6272, 'lon': 115.1553},
}

# Target variables: station_col -> description
TARGET_VARS = ['Ta', 'RH', 'WS', 'P']

# Dataset splits by time
SPLITS = {
    'train': ('2021-05-01', '2022-12-31'),
    'val':   ('2023-01-01', '2023-04-30'),
    'test':  ('2023-05-01', '2023-08-31'),
}

NEIGHBOR_SIZE = 5  # 5x5 neighborhood


# ============================================================
# Step 1: Merge ERA5 data
# ============================================================
def step1_merge_era5():
    print("=" * 60)
    print("Step 1: Merging ERA5 data")
    print("=" * 60)

    surface_out = os.path.join(PROCESSED_DIR, 'era5_surface.nc')
    pressure_out = os.path.join(PROCESSED_DIR, 'era5_pressure.nc')

    # --- Surface variables ---
    print("\n[1a] Merging surface variables...")
    surface_datasets = {}

    for var_long, var_short in SURFACE_VARS.items():
        year_datasets = []
        for year in YEARS:
            fname = f"era5_single_{var_long}_{year}.nc"
            fpath = os.path.join(ERA5_DIR, fname)
            ds = xr.open_dataset(fpath)
            # Drop extra coords that may cause merge issues
            for coord in ['number', 'expver']:
                if coord in ds.coords:
                    ds = ds.drop_vars(coord)
            year_datasets.append(ds)

        # Concat across years
        combined = xr.concat(year_datasets, dim='valid_time')
        # Crop time
        combined = combined.sel(valid_time=slice(TIME_START, TIME_END))
        # Rename data variable to short name
        data_var = [v for v in combined.data_vars][0]
        combined = combined.rename({data_var: var_short})
        surface_datasets[var_short] = combined[var_short]
        print(f"  {var_short}: {combined[var_short].shape}")

        for ds in year_datasets:
            ds.close()

    # Apply unit conversions
    print("\n  Applying unit conversions...")

    # Temperature: K -> °C
    for var in ['t2m', 'd2m', 'stl1']:
        surface_datasets[var] = surface_datasets[var] - 273.15
        print(f"    {var}: K -> degC")

    # Accumulated variables: de-accumulate to hourly
    # ERA5 accumulated vars reset every forecast cycle (06/18 UTC)
    # Hourly value = diff of consecutive steps; at reset points, value itself is the hourly accumulation
    for var in ['tp', 'ssrd', 'strd']:
        data = surface_datasets[var].values  # (time, lat, lon)
        hourly = np.zeros_like(data)
        hourly[0] = data[0]  # First timestep: use as-is
        for t in range(1, len(data)):
            diff = data[t] - data[t - 1]
            # At forecast reset points, diff will be negative -> use value directly
            mask = diff < 0
            hourly[t] = np.where(mask, data[t], diff)
        surface_datasets[var] = xr.DataArray(
            hourly,
            coords=surface_datasets[var].coords,
            dims=surface_datasets[var].dims,
        )
        unit_info = 'm/h' if var == 'tp' else 'J/m2/h'
        print(f"    {var}: de-accumulated -> {unit_info}")

    # Pressure: Pa -> hPa
    for var in ['sp', 'msl']:
        surface_datasets[var] = surface_datasets[var] / 100.0
        print(f"    {var}: Pa -> hPa")

    # Merge all surface into one dataset
    surface_ds = xr.Dataset(surface_datasets)
    # Drop pressure_level dim if exists (surface files may have a dummy dim)
    if 'pressure_level' in surface_ds.dims:
        surface_ds = surface_ds.squeeze('pressure_level', drop=True)

    surface_ds.to_netcdf(surface_out)
    print(f"\n  Saved: {surface_out}")
    print(f"  Time: {surface_ds.valid_time.values[0]} ~ {surface_ds.valid_time.values[-1]}")
    print(f"  Shape per var: {dict(surface_ds.dims)}")
    surface_ds.close()

    # --- Pressure level variables ---
    print("\n[1b] Merging pressure level variables...")
    pressure_datasets = {}

    for var_long, var_short in PRESSURE_VARS.items():
        for level in PRESSURE_LEVELS:
            channel_name = f"{var_short}_{level}"
            year_datasets = []
            for year in YEARS:
                fname = f"era5_pressure_{var_long}_{level}hPa_{year}.nc"
                fpath = os.path.join(ERA5_DIR, fname)
                ds = xr.open_dataset(fpath)
                for coord in ['number', 'expver']:
                    if coord in ds.coords:
                        ds = ds.drop_vars(coord)
                year_datasets.append(ds)

            combined = xr.concat(year_datasets, dim='valid_time')
            combined = combined.sel(valid_time=slice(TIME_START, TIME_END))
            # Squeeze pressure level dim
            if 'pressure_level' in combined.dims:
                combined = combined.squeeze('pressure_level', drop=True)
            data_var = [v for v in combined.data_vars][0]
            combined = combined.rename({data_var: channel_name})
            pressure_datasets[channel_name] = combined[channel_name]

            for ds in year_datasets:
                ds.close()

        print(f"  {var_short}: 7 levels done")

    # Unit conversions for pressure-level temperature: K -> °C
    for level in PRESSURE_LEVELS:
        key = f"t_{level}"
        if key in pressure_datasets:
            pressure_datasets[key] = pressure_datasets[key] - 273.15
    print("    t (all levels): K -> °C")

    pressure_ds = xr.Dataset(pressure_datasets)
    pressure_ds.to_netcdf(pressure_out)
    print(f"\n  Saved: {pressure_out}")
    print(f"  Variables: {len(pressure_ds.data_vars)} channels")
    pressure_ds.close()

    print("\nStep 1 complete.")
    return surface_out, pressure_out


# ============================================================
# Step 2: Align station data to hourly
# ============================================================
def step2_align_station_data():
    print("\n" + "=" * 60)
    print("Step 2: Aligning station data to hourly")
    print("=" * 60)

    # Read both train and test
    df_train = pd.read_csv(
        os.path.join(STATION_DIR, 'train_data.csv'), encoding='utf-8-sig'
    )
    df_test = pd.read_csv(
        os.path.join(STATION_DIR, 'test_data.csv'), encoding='utf-8-sig'
    )

    print(f"  Train: {len(df_train)} rows, {df_train['time'].iloc[0]} ~ {df_train['time'].iloc[-1]}")
    print(f"  Test:  {len(df_test)} rows, {df_test['time'].iloc[0]} ~ {df_test['time'].iloc[-1]}")

    # Combine
    df = pd.concat([df_train, df_test], ignore_index=True)
    df['time'] = pd.to_datetime(df['time'])
    df = df.sort_values('time').reset_index(drop=True)
    print(f"  Combined: {len(df)} rows, {df['time'].iloc[0]} ~ {df['time'].iloc[-1]}")

    # CRITICAL: Station data is in Beijing time (UTC+8), ERA5 is in UTC
    # Convert station time to UTC by subtracting 8 hours
    df['time'] = df['time'] - pd.Timedelta(hours=8)
    print(f"  Converted to UTC: {df['time'].iloc[0]} ~ {df['time'].iloc[-1]}")

    # Resample to hourly: floor to hour, then group and mean
    df['hour'] = df['time'].dt.floor('h')
    hourly = df.groupby('hour').mean(numeric_only=True)
    hourly.index.name = 'time'
    hourly = hourly.reset_index()

    # Crop to ERA5 time range
    hourly = hourly[
        (hourly['time'] >= TIME_START) & (hourly['time'] <= TIME_END)
    ].reset_index(drop=True)

    print(f"  Hourly: {len(hourly)} rows, {hourly['time'].iloc[0]} ~ {hourly['time'].iloc[-1]}")

    # Count missing values per station for target vars
    print("\n  Missing value counts (target variables):")
    for station in STATIONS:
        missing = {}
        for var in TARGET_VARS:
            col = f"{station}_{var}"
            if col in hourly.columns:
                n_miss = hourly[col].isna().sum()
                if n_miss > 0:
                    missing[var] = n_miss
        if missing:
            print(f"    {station}: {missing}")
        else:
            print(f"    {station}: no missing")

    return hourly


# ============================================================
# Step 3: Station-ERA5 grid mapping
# ============================================================
def step3_grid_mapping():
    print("\n" + "=" * 60)
    print("Step 3: Station-ERA5 grid mapping")
    print("=" * 60)

    # Load ERA5 grid coordinates
    surface_ds = xr.open_dataset(os.path.join(PROCESSED_DIR, 'era5_surface.nc'))
    era5_lats = surface_ds.latitude.values  # descending: 37.5, 37.25, ..., 36.0
    era5_lons = surface_ds.longitude.values  # ascending: 114.25, 114.5, ..., 115.75
    surface_ds.close()

    print(f"  ERA5 grid: lat {era5_lats}, lon {era5_lons}")
    print(f"  Grid size: {len(era5_lats)} x {len(era5_lons)}")

    mapping = {}
    half = NEIGHBOR_SIZE // 2  # 2

    for station, coords in STATIONS.items():
        slat, slon = coords['lat'], coords['lon']

        # Find nearest grid point
        lat_idx = int(np.argmin(np.abs(era5_lats - slat)))
        lon_idx = int(np.argmin(np.abs(era5_lons - slon)))

        nearest_lat = float(era5_lats[lat_idx])
        nearest_lon = float(era5_lons[lon_idx])

        # 5x5 neighborhood bounds
        row_start = lat_idx - half
        row_end = lat_idx + half + 1
        col_start = lon_idx - half
        col_end = lon_idx + half + 1

        # Check bounds
        complete = True
        if row_start < 0 or row_end > len(era5_lats):
            complete = False
            row_start = max(0, row_start)
            row_end = min(len(era5_lats), row_end)
        if col_start < 0 or col_end > len(era5_lons):
            complete = False
            col_start = max(0, col_start)
            col_end = min(len(era5_lons), col_end)

        actual_size = (row_end - row_start, col_end - col_start)

        mapping[station] = {
            'station_lat': slat,
            'station_lon': slon,
            'nearest_grid_lat': nearest_lat,
            'nearest_grid_lon': nearest_lon,
            'nearest_lat_idx': lat_idx,
            'nearest_lon_idx': lon_idx,
            'neighbor_row_slice': [row_start, row_end],
            'neighbor_col_slice': [col_start, col_end],
            'neighbor_size': list(actual_size),
            'is_5x5_complete': complete,
            'distance_km': float(
                np.sqrt(
                    ((slat - nearest_lat) * 111.32) ** 2
                    + ((slon - nearest_lon) * 111.32 * np.cos(np.radians(slat))) ** 2
                )
            ),
        }

        status = "5x5 complete" if complete else f"INCOMPLETE {actual_size}"
        print(
            f"  {station}: ({slat:.4f}, {slon:.4f}) -> "
            f"grid ({nearest_lat}, {nearest_lon}) idx=({lat_idx},{lon_idx}) "
            f"{status}, dist={mapping[station]['distance_km']:.2f}km"
        )

    # Save mapping
    mapping_path = os.path.join(PROCESSED_DIR, 'station_era5_mapping.json')
    with open(mapping_path, 'w', encoding='utf-8') as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
    print(f"\n  Saved: {mapping_path}")

    return mapping


# ============================================================
# Step 4 & 5: Build samples, normalize, split
# ============================================================
def step4_build_samples(station_hourly, mapping):
    print("\n" + "=" * 60)
    print("Step 4: Building training samples")
    print("=" * 60)

    # Load ERA5 data as numpy arrays
    print("  Loading ERA5 data...")
    surface_ds = xr.open_dataset(os.path.join(PROCESSED_DIR, 'era5_surface.nc'))
    pressure_ds = xr.open_dataset(os.path.join(PROCESSED_DIR, 'era5_pressure.nc'))

    era5_times = pd.DatetimeIndex(surface_ds.valid_time.values)

    # Build ordered channel list
    # Surface: 11 channels
    surface_var_names = list(SURFACE_VARS.values())  # ordered
    # Pressure: 6 vars x 7 levels = 42 channels
    pressure_channel_names = []
    for var_short in PRESSURE_VARS.values():
        for level in PRESSURE_LEVELS:
            pressure_channel_names.append(f"{var_short}_{level}")

    all_channel_names = surface_var_names + pressure_channel_names
    print(f"  Total channels: {len(all_channel_names)} ({len(surface_var_names)} surface + {len(pressure_channel_names)} pressure)")

    # Stack all ERA5 data: (time, lat, lon, channels)
    print("  Stacking ERA5 channels...")
    n_time = len(era5_times)
    n_lat = len(surface_ds.latitude)
    n_lon = len(surface_ds.longitude)
    n_channels = len(all_channel_names)

    era5_data = np.zeros((n_time, n_lat, n_lon, n_channels), dtype=np.float32)

    for i, var in enumerate(surface_var_names):
        era5_data[:, :, :, i] = surface_ds[var].values
    for i, ch_name in enumerate(pressure_channel_names):
        era5_data[:, :, :, len(surface_var_names) + i] = pressure_ds[ch_name].values

    surface_ds.close()
    pressure_ds.close()
    print(f"  ERA5 stacked shape: {era5_data.shape}")

    # Build time index for fast lookup
    era5_time_to_idx = {t: i for i, t in enumerate(era5_times)}

    # Station hourly time index
    station_times = pd.DatetimeIndex(station_hourly['time'])

    # Collect samples
    print("  Collecting samples...")
    all_X = []
    all_Y = {var: [] for var in TARGET_VARS}
    all_timestamps = []
    all_station_ids = []

    for station_name, info in mapping.items():
        r0, r1 = info['neighbor_row_slice']
        c0, c1 = info['neighbor_col_slice']
        actual_h, actual_w = r1 - r0, c1 - c0

        # Target columns
        target_cols = {}
        for var in TARGET_VARS:
            col = f"{station_name}_{var}"
            if col in station_hourly.columns:
                target_cols[var] = col

        n_samples = 0
        n_skipped_time = 0
        n_skipped_nan = 0

        for idx in range(len(station_hourly)):
            t = station_times[idx]

            # Check if this time exists in ERA5
            if t not in era5_time_to_idx:
                n_skipped_time += 1
                continue

            # Check if all target vars are valid
            has_nan = False
            target_values = {}
            for var in TARGET_VARS:
                if var in target_cols:
                    val = station_hourly.iloc[idx][target_cols[var]]
                    if pd.isna(val):
                        has_nan = True
                        break
                    target_values[var] = val
                else:
                    has_nan = True
                    break

            if has_nan:
                n_skipped_nan += 1
                continue

            # Extract ERA5 patch
            era5_idx = era5_time_to_idx[t]
            patch = era5_data[era5_idx, r0:r1, c0:c1, :]  # (h, w, 53)

            # Pad to 5x5 if incomplete
            if actual_h != NEIGHBOR_SIZE or actual_w != NEIGHBOR_SIZE:
                padded = np.zeros((NEIGHBOR_SIZE, NEIGHBOR_SIZE, n_channels), dtype=np.float32)
                # Center the actual data in the padded array
                pad_r = (NEIGHBOR_SIZE - actual_h) // 2
                pad_c = (NEIGHBOR_SIZE - actual_w) // 2
                padded[pad_r:pad_r + actual_h, pad_c:pad_c + actual_w, :] = patch
                patch = padded

            all_X.append(patch)
            for var in TARGET_VARS:
                all_Y[var].append(target_values[var])
            all_timestamps.append(str(t))
            all_station_ids.append(station_name)
            n_samples += 1

        print(f"    {station_name}: {n_samples} samples (skipped: {n_skipped_time} time mismatch, {n_skipped_nan} NaN)")

    # Convert to arrays
    X = np.array(all_X, dtype=np.float32)  # (N, 5, 5, 53)
    Y = {var: np.array(all_Y[var], dtype=np.float32) for var in TARGET_VARS}
    timestamps = np.array(all_timestamps)
    station_ids = np.array(all_station_ids)

    print(f"\n  Total samples: {len(X)}")
    print(f"  X shape: {X.shape}")

    # --- Step 5: Split and normalize ---
    print("\n" + "=" * 60)
    print("Step 5: Splitting and normalizing")
    print("=" * 60)

    ts_pd = pd.to_datetime(timestamps)

    split_indices = {}
    for split_name, (start, end) in SPLITS.items():
        mask = (ts_pd >= start) & (ts_pd <= end + ' 23:59:59')
        split_indices[split_name] = np.where(mask)[0]
        print(f"  {split_name}: {len(split_indices[split_name])} samples")

    # Compute normalization stats from TRAINING set only
    train_idx = split_indices['train']
    X_train = X[train_idx]

    # ERA5 stats: per-channel mean and std
    era5_mean = X_train.mean(axis=(0, 1, 2))  # (53,)
    era5_std = X_train.std(axis=(0, 1, 2))    # (53,)
    era5_std[era5_std < 1e-8] = 1.0  # Prevent division by zero

    era5_stats = {
        'channel_names': all_channel_names,
        'mean': era5_mean.tolist(),
        'std': era5_std.tolist(),
    }
    with open(os.path.join(NORM_DIR, 'era5_stats.json'), 'w') as f:
        json.dump(era5_stats, f, indent=2)
    print(f"  ERA5 stats saved ({len(all_channel_names)} channels)")

    # Target stats
    target_stats = {}
    for var in TARGET_VARS:
        y_train = Y[var][train_idx]
        target_stats[var] = {
            'mean': float(np.nanmean(y_train)),
            'std': float(np.nanstd(y_train)),
        }
        print(f"  {var}: mean={target_stats[var]['mean']:.4f}, std={target_stats[var]['std']:.4f}")

    with open(os.path.join(NORM_DIR, 'target_stats.json'), 'w') as f:
        json.dump(target_stats, f, indent=2)

    # Normalize all data using training stats
    X_norm = (X - era5_mean[np.newaxis, np.newaxis, np.newaxis, :]) / era5_std[np.newaxis, np.newaxis, np.newaxis, :]
    Y_norm = {}
    for var in TARGET_VARS:
        Y_norm[var] = (Y[var] - target_stats[var]['mean']) / target_stats[var]['std']

    # Save splits
    for split_name, idx in split_indices.items():
        save_dict = {
            'X': X_norm[idx],
            'Y_Ta': Y_norm['Ta'][idx],
            'Y_RH': Y_norm['RH'][idx],
            'Y_WS': Y_norm['WS'][idx],
            'Y_P': Y_norm['P'][idx],
            'timestamps': timestamps[idx],
            'station_ids': station_ids[idx],
        }
        save_path = os.path.join(SAMPLES_DIR, f'{split_name}_samples.npz')
        np.savez_compressed(save_path, **save_dict)
        size_mb = os.path.getsize(save_path) / 1024 / 1024
        print(f"  Saved {save_path} ({size_mb:.1f} MB)")

    # --- Data info ---
    data_info = {
        'total_samples': len(X),
        'splits': {name: len(idx) for name, idx in split_indices.items()},
        'input_shape': list(X.shape[1:]),  # (5, 5, 53)
        'n_channels': n_channels,
        'channel_names': all_channel_names,
        'target_vars': TARGET_VARS,
        'stations': list(STATIONS.keys()),
        'n_stations': len(STATIONS),
        'time_range': {'start': TIME_START, 'end': TIME_END},
        'split_ranges': SPLITS,
    }
    with open(os.path.join(OUT_DIR, 'data_info.json'), 'w', encoding='utf-8') as f:
        json.dump(data_info, f, ensure_ascii=False, indent=2)

    return X, Y, timestamps, station_ids, split_indices, era5_stats, target_stats, all_channel_names


# ============================================================
# Final report
# ============================================================
def report(X, Y, timestamps, station_ids, split_indices, era5_stats, target_stats, channel_names):
    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)

    # Dataset sizes
    print("\n1. Dataset sizes:")
    for name, idx in split_indices.items():
        print(f"   {name}: {len(idx)} samples")
    print(f"   Total: {len(X)}")

    # Data range check
    print("\n2. Data range check (raw, before normalization):")
    print(f"   X overall: min={X.min():.4f}, max={X.max():.4f}")
    for var in TARGET_VARS:
        print(f"   Y_{var}: min={Y[var].min():.4f}, max={Y[var].max():.4f}")

    # Per-station sample counts
    print("\n3. Per-station samples:")
    for station in STATIONS:
        n = np.sum(station_ids == station)
        print(f"   {station}: {n}")

    # File sizes
    print("\n4. Output file sizes:")
    for root, dirs, files in os.walk(OUT_DIR):
        for f in sorted(files):
            fpath = os.path.join(root, f)
            size = os.path.getsize(fpath)
            rel = os.path.relpath(fpath, OUT_DIR)
            if size > 1024 * 1024:
                print(f"   {rel}: {size / 1024 / 1024:.1f} MB")
            else:
                print(f"   {rel}: {size / 1024:.1f} KB")


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    import time
    t0 = time.time()

    # Step 1
    step1_merge_era5()

    # Step 2
    station_hourly = step2_align_station_data()

    # Step 3
    mapping = step3_grid_mapping()

    # Step 4 & 5
    X, Y, timestamps, station_ids, split_indices, era5_stats, target_stats, ch_names = \
        step4_build_samples(station_hourly, mapping)

    # Report
    report(X, Y, timestamps, station_ids, split_indices, era5_stats, target_stats, ch_names)

    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed:.1f}s")
