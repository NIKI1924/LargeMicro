"""
Chapter 6: Approach A - Baseline + SDNet + Bias Correction Pipeline
Runs entirely on CPU. No GPU or backbone model needed.

4 configs:
  1. Baseline: nearest grid point interpolation
  2. +SDNet:   SDNet-24ch downscaling
  3. +TTA:     nearest + rolling bias correction
  4. Full:     SDNet + rolling bias correction

Evaluated across:
  - 3 weather models (Pangu, GraphCast, FourCastNet)
  - 2 seasons (winter Jan 15-21, summer Jul 20-26)
  - Lead times (0-240h at 6h intervals)
  - 10 stations
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import torch

warnings.filterwarnings('ignore')

# Add SDNet code to path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, 'SDNet', 'code'))

from model_v2 import SDNetConvNeXt

# ================================================================
# Configuration
# ================================================================
NC_DIR = os.path.join(BASE_DIR, 'noaa_quzhou')
OBS_PATH = os.path.join(BASE_DIR, 'QUZHOU', 'processed', 'final', 'test_data.csv')
SDNET_WEIGHT = os.path.join(BASE_DIR, 'SDNet', 'results_24ch', 'sdnet_convnext_24ch', 'best.pth')
NORM_DIR = os.path.join(BASE_DIR, 'SDNet', 'normalization_24ch')
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

WEATHER_MODELS = ['pangu', 'graphcast', 'fourcastnet_v2']

SEASONS = {
    'winter': {'date_prefix': '202301', 'days': list(range(15, 22))},
    'summer': {'date_prefix': '202307', 'days': list(range(20, 27))},
}

STATION_NAMES = ['实验站', '王庄', '育苗园', '槐桥', '南里岳',
                 '安寨', '白寨', '大河道', '侯村', '依庄']

STATION_COORDS = {
    '实验站': (36.8675, 115.0119), '王庄':   (36.8633, 115.0300),
    '育苗园': (36.8089, 114.9983), '槐桥':   (36.7628, 115.0000),
    '南里岳': (36.7744, 115.0072), '安寨':   (36.6853, 114.9581),
    '白寨':   (36.7006, 114.9203), '大河道': (36.6733, 114.9278),
    '侯村':   (36.6492, 115.1078), '依庄':   (36.6272, 115.1553),
}

# 24ch channel indices in original 53ch (for reference)
CHANNEL_24_NAMES = [
    'u10', 'v10', 't2m', 'msl',
    'z_500', 'z_700', 'z_850', 'z_925', 'z_1000',
    't_500', 't_700', 't_850', 't_925', 't_1000',
    'u_500', 'u_700', 'u_850', 'u_925', 'u_1000',
    'v_500', 'v_700', 'v_850', 'v_925', 'v_1000',
]

UPPER_LEVELS = [500, 700, 850, 925, 1000]

LEADTIME_GROUPS = {
    'short':  (0, 48),
    'medium': (48, 120),
    'long':   (120, 240),
}


# ================================================================
# Data Loading
# ================================================================
def load_normalization():
    """Load ERA5 24ch normalization stats and target stats."""
    with open(os.path.join(NORM_DIR, 'era5_stats_24ch.json'), encoding='utf-8') as f:
        era5_stats = json.load(f)
    with open(os.path.join(NORM_DIR, 'target_stats.json'), encoding='utf-8') as f:
        target_stats = json.load(f)
    return (
        np.array(era5_stats['mean'], dtype=np.float32),
        np.array(era5_stats['std'], dtype=np.float32),
        target_stats['Ta']['mean'],
        target_stats['Ta']['std'],
    )


def load_observations():
    """Load station observations, convert to UTC, return DataFrame."""
    print("Loading observations...")
    df = pd.read_csv(OBS_PATH, encoding='utf-8-sig')
    df['time'] = pd.to_datetime(df['time'])
    # Station data is Beijing time (UTC+8), convert to UTC
    df['time'] = df['time'] - pd.Timedelta(hours=8)
    df = df.set_index('time').sort_index()
    print(f"  {len(df)} rows, {df.index[0]} ~ {df.index[-1]}")
    return df


def load_sdnet_model():
    """Load SDNet-ConvNeXt 24ch model on CPU."""
    print("Loading SDNet-24ch model...")
    model = SDNetConvNeXt(in_channels=24)
    state = torch.load(SDNET_WEIGHT, map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print(f"  Loaded from {SDNET_WEIGHT}")
    return model


def extract_24ch_from_nc(ds):
    """
    Extract 24 shared channels from NC dataset.
    Returns: dict with arrays shaped (time, lat, lon) or (time, level, lat, lon)

    Unit conversions:
      t2 (K -> °C), msl (Pa -> hPa), t at levels (K -> °C)
    """
    data = {}

    # Surface variables
    data['u10'] = ds['u10'].values.astype(np.float32)
    data['v10'] = ds['v10'].values.astype(np.float32)
    data['t2m'] = ds['t2'].values.astype(np.float32) - 273.15  # K -> °C
    data['msl'] = ds['msl'].values.astype(np.float32) / 100.0  # Pa -> hPa

    # Upper-air variables at 5 levels
    levels = ds['level'].values  # [500, 700, 850, 925, 1000]
    level_to_idx = {int(lev): i for i, lev in enumerate(levels)}

    for var in ['z', 'u', 'v']:
        for lev in UPPER_LEVELS:
            li = level_to_idx[lev]
            data[f'{var}_{lev}'] = ds[var].values[:, li, :, :].astype(np.float32)

    for lev in UPPER_LEVELS:
        li = level_to_idx[lev]
        data[f't_{lev}'] = ds['t'].values[:, li, :, :].astype(np.float32) - 273.15  # K -> °C

    return data


def build_24ch_array(data_dict, lats, lons):
    """
    Stack 24 variables into (time, lat, lon, 24) array in correct channel order.
    """
    n_time = data_dict['u10'].shape[0]
    n_lat = len(lats)
    n_lon = len(lons)
    arr = np.zeros((n_time, n_lat, n_lon, 24), dtype=np.float32)

    for i, ch_name in enumerate(CHANNEL_24_NAMES):
        arr[:, :, :, i] = data_dict[ch_name]

    return arr


def find_station_grid_indices(lats, lons):
    """
    Find nearest grid point and 5x5 patch indices for each station.
    Returns: dict of station_name -> (lat_idx, lon_idx, row_slice, col_slice)
    """
    mapping = {}
    for sname, (slat, slon) in STATION_COORDS.items():
        lat_idx = int(np.argmin(np.abs(lats - slat)))
        lon_idx = int(np.argmin(np.abs(lons - slon)))

        # 5x5 patch
        r0 = max(0, lat_idx - 2)
        r1 = min(len(lats), lat_idx + 3)
        c0 = max(0, lon_idx - 2)
        c1 = min(len(lons), lon_idx + 3)

        # Pad if needed
        pad_r = (5 - (r1 - r0), 0) if r1 - r0 < 5 else (0, 0)
        pad_c = (5 - (c1 - c0), 0) if c1 - c0 < 5 else (0, 0)

        mapping[sname] = {
            'lat_idx': lat_idx, 'lon_idx': lon_idx,
            'row_slice': (r0, r1), 'col_slice': (c0, c1),
            'pad_r': pad_r, 'pad_c': pad_c,
            'nearest_lat': float(lats[lat_idx]),
            'nearest_lon': float(lons[lon_idx]),
        }
    return mapping


# ================================================================
# SDNet Inference
# ================================================================
@torch.no_grad()
def sdnet_predict_batch(model, patches_24ch, station_ids, era5_mean, era5_std, ta_mean, ta_std):
    """
    Run SDNet on a batch of 24ch patches.

    Args:
        patches_24ch: (N, 5, 5, 24) raw (unit-converted) patches
        station_ids: (N,) integer station IDs
        era5_mean/std: (24,) normalization stats
        ta_mean/std: scalars for target denormalization

    Returns:
        predictions_degC: (N,) temperature in °C
    """
    # Normalize
    patches_norm = (patches_24ch - era5_mean) / era5_std  # (N, 5, 5, 24)

    # Transpose to (N, 24, 5, 5) for Conv2D
    X = torch.from_numpy(patches_norm.transpose(0, 3, 1, 2)).float()
    sid = torch.tensor(station_ids, dtype=torch.long)

    pred_norm = model(X, sid).numpy()  # (N,)

    # Denormalize
    pred_degC = pred_norm * ta_std + ta_mean
    return pred_degC


# ================================================================
# Bias Correction
# ================================================================
def rolling_bias_correction(predictions, observations, window=5):
    """
    Apply rolling bias correction across forecast init times.

    For each init_time i, use mean bias from init_times [max(0, i-window) : i]
    to correct predictions.

    Args:
        predictions: dict of init_time -> array of predictions (n_steps,)
        observations: dict of init_time -> array of observations (n_steps,)
        window: number of previous init_times to use

    Returns:
        corrected: dict of init_time -> corrected predictions
    """
    init_times = sorted(predictions.keys())
    corrected = {}
    bias_history = []  # list of per-step bias arrays

    for i, init_t in enumerate(init_times):
        pred = predictions[init_t]
        obs = observations[init_t]

        if len(bias_history) == 0:
            # First forecast: no correction available
            corrected[init_t] = pred.copy()
        else:
            # Use recent bias estimates
            recent = bias_history[-window:]
            # Average bias at each lead time step
            max_len = max(len(b) for b in recent)
            bias_sum = np.zeros(max_len)
            bias_count = np.zeros(max_len)
            for b in recent:
                bias_sum[:len(b)] += b
                bias_count[:len(b)] += 1
            bias_count[bias_count == 0] = 1
            avg_bias = bias_sum / bias_count
            # Apply correction (clip to available length)
            correction = avg_bias[:len(pred)]
            corrected[init_t] = pred - correction

        # Compute bias for this forecast (for future use)
        valid = ~np.isnan(obs) & ~np.isnan(pred)
        bias = np.full_like(pred, np.nan)
        bias[valid] = pred[valid] - obs[valid]
        bias_history.append(bias)

    return corrected


# ================================================================
# Evaluation
# ================================================================
def compute_metrics(pred, true):
    """Compute RMSE, MAE, R², Bias for valid (non-NaN) pairs."""
    valid = ~np.isnan(pred) & ~np.isnan(true)
    if valid.sum() < 2:
        return {'rmse': np.nan, 'mae': np.nan, 'r2': np.nan, 'bias': np.nan, 'n': 0}

    p, t = pred[valid], true[valid]
    rmse = float(np.sqrt(np.mean((p - t) ** 2)))
    mae = float(np.mean(np.abs(p - t)))
    ss_res = np.sum((t - p) ** 2)
    ss_tot = np.sum((t - np.mean(t)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 1e-8 else np.nan
    bias = float(np.mean(p - t))
    return {'rmse': rmse, 'mae': mae, 'r2': r2, 'bias': bias, 'n': int(valid.sum())}


# ================================================================
# Main Pipeline
# ================================================================
def process_one_nc(nc_path, model_name, obs_df, sdnet_model, station_mapping,
                   era5_mean, era5_std, ta_mean, ta_std):
    """
    Process one NC file. Returns a list of prediction records.

    Each record: {init_time, valid_time, lead_hours, station, model,
                  obs_Ta, baseline_pred, sdnet_pred}
    """
    ds = xr.open_dataset(nc_path)
    times = pd.DatetimeIndex(ds['time'].values)
    lats = ds['latitude'].values
    lons = ds['longitude'].values

    # Extract 24ch data
    data_dict = extract_24ch_from_nc(ds)
    arr_24ch = build_24ch_array(data_dict, lats, lons)  # (T, lat, lon, 24)

    # Raw t2m for baseline (nearest interpolation)
    t2m_raw = data_dict['t2m']  # (T, lat, lon) already in °C

    init_time = times[0]

    records = []

    for sid, sname in enumerate(STATION_NAMES):
        info = station_mapping[sname]
        li, lo = info['lat_idx'], info['lon_idx']
        r0, r1 = info['row_slice']
        c0, c1 = info['col_slice']

        # Baseline: nearest grid point
        baseline_pred = t2m_raw[:, li, lo]  # (T,)

        # SDNet: extract 5x5 patches
        patches = arr_24ch[:, r0:r1, c0:c1, :]  # (T, h, w, 24)
        # Pad if needed
        if patches.shape[1] < 5 or patches.shape[2] < 5:
            padded = np.zeros((patches.shape[0], 5, 5, 24), dtype=np.float32)
            padded[:, :patches.shape[1], :patches.shape[2], :] = patches
            patches = padded

        station_ids = np.full(len(times), sid, dtype=np.int64)
        sdnet_pred = sdnet_predict_batch(
            sdnet_model, patches, station_ids,
            era5_mean, era5_std, ta_mean, ta_std
        )

        # Match with observations
        for t_idx, vtime in enumerate(times):
            lead_hours = (vtime - init_time).total_seconds() / 3600.0

            # Find observation (within 30min tolerance)
            obs_val = np.nan
            obs_col = f'{sname}_Ta'
            if obs_col in obs_df.columns:
                # Find nearest observation time
                time_diff = abs(obs_df.index - vtime)
                min_diff_idx = time_diff.argmin()
                if time_diff[min_diff_idx] <= pd.Timedelta(minutes=30):
                    obs_val = obs_df.iloc[min_diff_idx][obs_col]

            records.append({
                'model': model_name,
                'init_time': str(init_time),
                'valid_time': str(vtime),
                'lead_hours': lead_hours,
                'station': sname,
                'station_id': sid,
                'obs_Ta': obs_val,
                'baseline_pred': float(baseline_pred[t_idx]),
                'sdnet_pred': float(sdnet_pred[t_idx]),
            })

    ds.close()
    return records


def apply_bias_correction_all(df):
    """Apply rolling bias correction to baseline and SDNet predictions."""
    corrected_records = []

    for model in df['model'].unique():
        for station in df['station'].unique():
            sub = df[(df['model'] == model) & (df['station'] == station)].copy()
            init_times = sorted(sub['init_time'].unique())

            # Build per-init prediction/observation arrays
            baseline_preds = {}
            sdnet_preds = {}
            obs_vals = {}

            for init_t in init_times:
                chunk = sub[sub['init_time'] == init_t].sort_values('lead_hours')
                baseline_preds[init_t] = chunk['baseline_pred'].values
                sdnet_preds[init_t] = chunk['sdnet_pred'].values
                obs_vals[init_t] = chunk['obs_Ta'].values

            # Apply rolling bias correction
            baseline_corrected = rolling_bias_correction(baseline_preds, obs_vals, window=5)
            sdnet_corrected = rolling_bias_correction(sdnet_preds, obs_vals, window=5)

            # Merge back
            for init_t in init_times:
                chunk = sub[sub['init_time'] == init_t].sort_values('lead_hours')
                for idx, (_, row) in enumerate(chunk.iterrows()):
                    rec = row.to_dict()
                    rec['baseline_bc'] = float(baseline_corrected[init_t][idx]) \
                        if idx < len(baseline_corrected[init_t]) else np.nan
                    rec['sdnet_bc'] = float(sdnet_corrected[init_t][idx]) \
                        if idx < len(sdnet_corrected[init_t]) else np.nan
                    corrected_records.append(rec)

    return pd.DataFrame(corrected_records)


def run_pipeline():
    """Main entry point."""
    print("=" * 70)
    print("Chapter 6 Approach A: Baseline + SDNet + Bias Correction")
    print("=" * 70)

    # Load resources
    era5_mean, era5_std, ta_mean, ta_std = load_normalization()
    obs_df = load_observations()
    sdnet_model = load_sdnet_model()

    # Get grid info from a sample file
    sample_files = sorted([f for f in os.listdir(os.path.join(NC_DIR, 'pangu'))
                          if f.endswith('.nc') and os.path.getsize(
                              os.path.join(NC_DIR, 'pangu', f)) > 1000])
    sample_ds = xr.open_dataset(os.path.join(NC_DIR, 'pangu', sample_files[0]))
    lats = sample_ds['latitude'].values
    lons = sample_ds['longitude'].values
    sample_ds.close()

    station_mapping = find_station_grid_indices(lats, lons)
    print("\nStation-grid mapping:")
    for sname, info in station_mapping.items():
        print(f"  {sname}: grid({info['nearest_lat']:.2f}, {info['nearest_lon']:.2f})")

    # Process all NC files
    all_records = []
    for wmodel in WEATHER_MODELS:
        model_dir = os.path.join(NC_DIR, wmodel)
        for season_name, season_info in SEASONS.items():
            nc_files = []
            for day in season_info['days']:
                for hour in ['00', '12']:
                    fname = f'quzhou_{wmodel}_{season_info["date_prefix"]}{day:02d}{hour}.nc'
                    fpath = os.path.join(model_dir, fname)
                    if os.path.exists(fpath) and os.path.getsize(fpath) > 1000:
                        nc_files.append(fpath)

            print(f"\n--- {wmodel} / {season_name}: {len(nc_files)} files ---")

            for i, nc_path in enumerate(nc_files):
                fname = os.path.basename(nc_path)
                records = process_one_nc(
                    nc_path, wmodel, obs_df, sdnet_model,
                    station_mapping, era5_mean, era5_std, ta_mean, ta_std
                )
                all_records.extend(records)
                n_valid = sum(1 for r in records if not np.isnan(r['obs_Ta']))
                print(f"  [{i+1}/{len(nc_files)}] {fname}: "
                      f"{len(records)} predictions, {n_valid} with obs")

    # Create DataFrame
    df = pd.DataFrame(all_records)
    print(f"\nTotal predictions: {len(df)}")
    print(f"With observations: {(~df['obs_Ta'].isna()).sum()}")

    # Save raw predictions
    raw_path = os.path.join(RESULTS_DIR, 'raw_predictions.csv')
    df.to_csv(raw_path, index=False, encoding='utf-8-sig')
    print(f"Saved: {raw_path}")

    # Apply bias correction
    print("\nApplying rolling bias correction...")
    df_bc = apply_bias_correction_all(df)

    # Determine season from init_time
    df_bc['season'] = df_bc['init_time'].apply(
        lambda x: 'winter' if '2023-01' in x else 'summer'
    )

    # Determine lead time group
    def get_lt_group(h):
        for name, (lo, hi) in LEADTIME_GROUPS.items():
            if lo <= h < hi:
                return name
        return 'long'
    df_bc['lt_group'] = df_bc['lead_hours'].apply(get_lt_group)

    # Save full results
    full_path = os.path.join(RESULTS_DIR, 'full_predictions.csv')
    df_bc.to_csv(full_path, index=False, encoding='utf-8-sig')
    print(f"Saved: {full_path}")

    # ================================================================
    # Evaluation
    # ================================================================
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    # Filter to rows with valid observations
    df_eval = df_bc.dropna(subset=['obs_Ta']).copy()
    print(f"Evaluating on {len(df_eval)} prediction-observation pairs")

    configs = {
        'Baseline': 'baseline_pred',
        '+SDNet': 'sdnet_pred',
        '+TTA(BC)': 'baseline_bc',
        'Full(SD+BC)': 'sdnet_bc',
    }

    # --- Overall comparison table ---
    print("\n--- Overall Comparison ---")
    header = f"{'Config':<14} {'RMSE(°C)':>9} {'MAE(°C)':>9} {'R²':>8} {'Bias':>8} {'N':>7}"
    print(header)
    print("-" * len(header))

    overall_results = []
    for config_name, col in configs.items():
        m = compute_metrics(df_eval[col].values, df_eval['obs_Ta'].values)
        print(f"{config_name:<14} {m['rmse']:>9.3f} {m['mae']:>9.3f} "
              f"{m['r2']:>8.4f} {m['bias']:>8.3f} {m['n']:>7d}")
        overall_results.append({'config': config_name, **m})

    # --- By weather model ---
    print("\n--- By Weather Model ---")
    model_results = []
    for wmodel in WEATHER_MODELS:
        sub = df_eval[df_eval['model'] == wmodel]
        print(f"\n  {wmodel} ({len(sub)} samples):")
        for config_name, col in configs.items():
            m = compute_metrics(sub[col].values, sub['obs_Ta'].values)
            print(f"    {config_name:<14} RMSE={m['rmse']:.3f}  MAE={m['mae']:.3f}  R²={m['r2']:.4f}")
            model_results.append({'model': wmodel, 'config': config_name, **m})

    # --- By season ---
    print("\n--- By Season ---")
    season_results = []
    for season in ['winter', 'summer']:
        sub = df_eval[df_eval['season'] == season]
        print(f"\n  {season} ({len(sub)} samples):")
        for config_name, col in configs.items():
            m = compute_metrics(sub[col].values, sub['obs_Ta'].values)
            print(f"    {config_name:<14} RMSE={m['rmse']:.3f}  MAE={m['mae']:.3f}  R²={m['r2']:.4f}")
            season_results.append({'season': season, 'config': config_name, **m})

    # --- By lead time group ---
    print("\n--- By Lead Time ---")
    leadtime_results = []
    for lt_name in ['short', 'medium', 'long']:
        sub = df_eval[df_eval['lt_group'] == lt_name]
        lo, hi = LEADTIME_GROUPS[lt_name]
        print(f"\n  {lt_name} ({lo}-{hi}h, {len(sub)} samples):")
        for config_name, col in configs.items():
            m = compute_metrics(sub[col].values, sub['obs_Ta'].values)
            print(f"    {config_name:<14} RMSE={m['rmse']:.3f}  MAE={m['mae']:.3f}")
            leadtime_results.append({'lt_group': lt_name, 'config': config_name, **m})

    # --- By station ---
    print("\n--- By Station ---")
    station_results = []
    for sname in STATION_NAMES:
        sub = df_eval[df_eval['station'] == sname]
        best_config = None
        best_rmse = float('inf')
        for config_name, col in configs.items():
            m = compute_metrics(sub[col].values, sub['obs_Ta'].values)
            station_results.append({'station': sname, 'config': config_name, **m})
            if m['rmse'] < best_rmse:
                best_rmse = m['rmse']
                best_config = config_name
        baseline_m = compute_metrics(sub['baseline_pred'].values, sub['obs_Ta'].values)
        full_m = compute_metrics(sub['sdnet_bc'].values, sub['obs_Ta'].values)
        improve = (baseline_m['rmse'] - full_m['rmse']) / baseline_m['rmse'] * 100 \
            if baseline_m['rmse'] > 0 else 0
        print(f"  {sname}: Baseline RMSE={baseline_m['rmse']:.2f} → Full={full_m['rmse']:.2f} "
              f"({improve:+.1f}%), best={best_config}")

    # --- Lead time curve (per 6h step) ---
    print("\n--- Lead Time Curve ---")
    lt_curve = []
    lead_hours_all = sorted(df_eval['lead_hours'].unique())
    for lh in lead_hours_all:
        sub = df_eval[df_eval['lead_hours'] == lh]
        row = {'lead_hours': lh}
        for config_name, col in configs.items():
            m = compute_metrics(sub[col].values, sub['obs_Ta'].values)
            row[f'{config_name}_rmse'] = m['rmse']
            row[f'{config_name}_mae'] = m['mae']
        lt_curve.append(row)
    lt_curve_df = pd.DataFrame(lt_curve)

    # --- Full cross table: model × season ---
    print("\n--- Cross Table: Model × Season (RMSE °C) ---")
    cross_results = []
    for wmodel in WEATHER_MODELS:
        for season in ['winter', 'summer']:
            sub = df_eval[(df_eval['model'] == wmodel) & (df_eval['season'] == season)]
            row = {'model': wmodel, 'season': season, 'n': len(sub)}
            for config_name, col in configs.items():
                m = compute_metrics(sub[col].values, sub['obs_Ta'].values)
                row[f'{config_name}_rmse'] = m['rmse']
                row[f'{config_name}_mae'] = m['mae']
                row[f'{config_name}_r2'] = m['r2']
            cross_results.append(row)

    cross_df = pd.DataFrame(cross_results)
    print(cross_df.to_string(index=False))

    # ================================================================
    # Save all results
    # ================================================================
    pd.DataFrame(overall_results).to_csv(
        os.path.join(RESULTS_DIR, 'overall_comparison.csv'), index=False)
    pd.DataFrame(model_results).to_csv(
        os.path.join(RESULTS_DIR, 'by_model.csv'), index=False)
    pd.DataFrame(season_results).to_csv(
        os.path.join(RESULTS_DIR, 'by_season.csv'), index=False)
    pd.DataFrame(leadtime_results).to_csv(
        os.path.join(RESULTS_DIR, 'by_leadtime_group.csv'), index=False)
    pd.DataFrame(station_results).to_csv(
        os.path.join(RESULTS_DIR, 'by_station.csv'), index=False)
    lt_curve_df.to_csv(
        os.path.join(RESULTS_DIR, 'leadtime_curve.csv'), index=False)
    cross_df.to_csv(
        os.path.join(RESULTS_DIR, 'cross_table.csv'), index=False)

    # Improvement summary
    print("\n--- Improvement Summary (Full vs Baseline) ---")
    for wmodel in WEATHER_MODELS:
        sub = df_eval[df_eval['model'] == wmodel]
        base_m = compute_metrics(sub['baseline_pred'].values, sub['obs_Ta'].values)
        full_m = compute_metrics(sub['sdnet_bc'].values, sub['obs_Ta'].values)
        improve = (base_m['rmse'] - full_m['rmse']) / base_m['rmse'] * 100
        print(f"  {wmodel}: {base_m['rmse']:.3f} → {full_m['rmse']:.3f} ({improve:+.1f}%)")

    print(f"\nAll results saved to {RESULTS_DIR}")
    print("Done!")


if __name__ == '__main__':
    run_pipeline()
