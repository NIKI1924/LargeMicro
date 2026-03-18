#!/usr/bin/env python3
"""
Chapter 6: Cross-Station Validation Experiment
Train SDNet on 8 stations, test on 2 held-out stations (白寨, 依庄)
with 4 embedding strategies (Nearest, Average, Zero, Interpolate).

Runs on server with GPU.
"""

import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
import xarray as xr

# Paths
CH6_DIR = '/mnt/a/xrx/chapter6'
SDNET_DIR = '/mnt/a/xrx/SDNet'
NC_DIR = os.path.join(CH6_DIR, 'nc')
OBS_PATH = os.path.join(CH6_DIR, 'obs', 'test_data.csv')
NORM_DIR = os.path.join(CH6_DIR, 'sdnet')
RESULTS_DIR = os.path.join(CH6_DIR, 'results', 'cross_station')
os.makedirs(RESULTS_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(CH6_DIR, 'code'))
from model_v2 import SDNetConvNeXt, count_params

# ================================================================
# Configuration
# ================================================================
STATION_NAMES = ['实验站', '王庄', '育苗园', '槐桥', '南里岳',
                 '安寨', '白寨', '大河道', '侯村', '依庄']

STATION_COORDS = {
    '实验站': (36.8675, 115.0119), '王庄':   (36.8633, 115.0300),
    '育苗园': (36.8089, 114.9983), '槐桥':   (36.7628, 115.0000),
    '南里岳': (36.7744, 115.0072), '安寨':   (36.6853, 114.9581),
    '白寨':   (36.7006, 114.9203), '大河道': (36.6733, 114.9278),
    '侯村':   (36.6492, 115.1078), '依庄':   (36.6272, 115.1553),
}

TRAIN_STATION_IDS = [0, 1, 2, 3, 4, 5, 7, 8]  # exclude 白寨(6), 依庄(9)
TEST_STATION_IDS = [6, 9]
TEST_STATION_NAMES = ['白寨', '依庄']

CHANNEL_24_NAMES = [
    'u10', 'v10', 't2m', 'msl',
    'z_500', 'z_700', 'z_850', 'z_925', 'z_1000',
    't_500', 't_700', 't_850', 't_925', 't_1000',
    'u_500', 'u_700', 'u_850', 'u_925', 'u_1000',
    'v_500', 'v_700', 'v_850', 'v_925', 'v_1000',
]
UPPER_LEVELS = [500, 700, 850, 925, 1000]

WEATHER_MODELS = ['pangu', 'graphcast', 'fourcastnet_v2']
SEASONS = {
    'winter': {'date_prefix': '202301', 'days': list(range(15, 22))},
    'summer': {'date_prefix': '202307', 'days': list(range(20, 27))},
}

# Training config
BATCH_SIZE = 256
EPOCHS = 50
LR = 1e-3
PATIENCE = 10


# ================================================================
# Part 1: Filter + Train
# ================================================================
def filter_and_train(device):
    """Filter 24ch samples to 8 stations and train SDNet."""
    from torch.utils.data import DataLoader, TensorDataset

    print("=" * 60)
    print("Part 1: Filter data and train 8-station SDNet")
    print("=" * 60)

    # Station name to ID mapping
    station_to_id = {name: i for i, name in enumerate(STATION_NAMES)}

    # Load and filter samples
    datasets = {}
    for split in ['train', 'val', 'test']:
        path = os.path.join(SDNET_DIR, 'samples_24ch', f'{split}_samples.npz')
        data = np.load(path, allow_pickle=True)
        X = data['X']  # (N, 5, 5, 24)
        Y = data['Y_Ta']
        sids_str = data['station_ids']

        # Convert station names to IDs
        sids = np.array([station_to_id.get(s, -1) for s in sids_str])

        # Filter: keep only training stations
        mask = np.isin(sids, TRAIN_STATION_IDS)
        X_filt = X[mask]
        Y_filt = Y[mask]
        sids_filt = sids[mask]

        datasets[split] = (X_filt, Y_filt, sids_filt)
        print(f"  {split}: {len(X)} -> {len(X_filt)} samples "
              f"(removed {len(X)-len(X_filt)} from test stations)")

    # Create DataLoaders
    def make_loader(X, Y, sids, shuffle):
        X_t = torch.from_numpy(X.transpose(0, 3, 1, 2)).float()  # (N, 24, 5, 5)
        Y_t = torch.from_numpy(Y).float()
        S_t = torch.from_numpy(sids).long()
        ds = TensorDataset(X_t, Y_t, S_t)
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                          num_workers=2, pin_memory=True)

    train_loader = make_loader(*datasets['train'], shuffle=True)
    val_loader = make_loader(*datasets['val'], shuffle=False)
    test_loader = make_loader(*datasets['test'], shuffle=False)

    # Train
    model = SDNetConvNeXt(in_channels=24, n_stations=10).to(device)
    print(f"\n  Model params: {count_params(model):,}")

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    crit = nn.MSELoss()

    best_val = float('inf')
    patience_cnt = 0
    best_epoch = 0
    save_path = os.path.join(RESULTS_DIR, 'sdnet_8station.pth')

    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        train_loss = 0
        n = 0
        for X, Y, S in train_loader:
            X, Y, S = X.to(device), Y.to(device), S.to(device)
            opt.zero_grad()
            loss = crit(model(X, S), Y)
            loss.backward()
            opt.step()
            train_loss += loss.item()
            n += 1
        train_loss /= n

        # Validate
        model.eval()
        val_loss = 0
        n = 0
        with torch.no_grad():
            for X, Y, S in val_loader:
                X, Y, S = X.to(device), Y.to(device), S.to(device)
                val_loss += crit(model(X, S), Y).item()
                n += 1
        val_loss /= n

        sched.step(val_loss)

        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            best_epoch = epoch
            patience_cnt = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_cnt += 1

        if epoch <= 5 or epoch % 10 == 0 or improved or patience_cnt >= PATIENCE:
            marker = ' *' if improved else ''
            print(f"  Epoch {epoch:3d} | train={train_loss:.4f} val={val_loss:.4f}{marker}")

        if patience_cnt >= PATIENCE:
            print(f"  Early stop at epoch {epoch}")
            break

    # Load best and test
    model.load_state_dict(torch.load(save_path, weights_only=True))
    model.eval()

    # Test on 8 training stations
    test_preds, test_targets = [], []
    with torch.no_grad():
        for X, Y, S in test_loader:
            X, S = X.to(device), S.to(device)
            pred = model(X, S)
            test_preds.extend(pred.cpu().numpy())
            test_targets.extend(Y.numpy())

    test_preds = np.array(test_preds)
    test_targets = np.array(test_targets)
    rmse = np.sqrt(np.mean((test_preds - test_targets) ** 2))

    # Load target stats for denormalization
    with open(os.path.join(NORM_DIR, 'target_stats.json')) as f:
        ts = json.load(f)
    ta_std = ts['Ta']['std']

    print(f"\n  8-station SDNet: best_epoch={best_epoch}, "
          f"test RMSE={rmse:.4f} ({rmse*ta_std:.2f}°C)")
    print(f"  Saved: {save_path}")

    return model


# ================================================================
# Part 2: Extract Embeddings + Compute Strategies
# ================================================================
def compute_strategy_embeddings(model):
    """Extract trained embeddings and compute 4 strategies for test stations."""
    print("\n" + "=" * 60)
    print("Part 2: Compute embedding strategies")
    print("=" * 60)

    # Extract all embeddings
    embed_weight = model.station_embed.weight.detach().cpu()  # (10, 16)
    embed_dim = embed_weight.shape[1]

    # Trained embeddings (8 stations)
    trained_embeds = {sid: embed_weight[sid].numpy().tolist()
                      for sid in TRAIN_STATION_IDS}

    # Save trained embeddings
    embed_info = {STATION_NAMES[sid]: trained_embeds[sid]
                  for sid in TRAIN_STATION_IDS}
    with open(os.path.join(RESULTS_DIR, 'station_embeddings.json'), 'w',
              encoding='utf-8') as f:
        json.dump(embed_info, f, ensure_ascii=False, indent=2)

    # Compute strategies for each test station
    strategies = {}
    for test_sid in TEST_STATION_IDS:
        test_name = STATION_NAMES[test_sid]
        test_lat, test_lon = STATION_COORDS[test_name]

        # S1: Nearest trained station
        min_dist = float('inf')
        nearest_sid = None
        for sid in TRAIN_STATION_IDS:
            sname = STATION_NAMES[sid]
            slat, slon = STATION_COORDS[sname]
            dist = np.sqrt(((test_lat - slat) * 111.32) ** 2 +
                          ((test_lon - slon) * 111.32 * np.cos(np.radians(test_lat))) ** 2)
            if dist < min_dist:
                min_dist = dist
                nearest_sid = sid
        s1_embed = embed_weight[nearest_sid].clone()
        print(f"  {test_name} S1(Nearest): {STATION_NAMES[nearest_sid]} ({min_dist:.1f}km)")

        # S2: Average of all trained embeddings
        s2_embed = torch.stack([embed_weight[sid] for sid in TRAIN_STATION_IDS]).mean(0)

        # S3: Zero vector
        s3_embed = torch.zeros(embed_dim)

        # S4: Distance-weighted interpolation
        weights = []
        embeds = []
        for sid in TRAIN_STATION_IDS:
            sname = STATION_NAMES[sid]
            slat, slon = STATION_COORDS[sname]
            dist = np.sqrt(((test_lat - slat) * 111.32) ** 2 +
                          ((test_lon - slon) * 111.32 * np.cos(np.radians(test_lat))) ** 2)
            weights.append(1.0 / (dist + 0.1))  # avoid div by zero
            embeds.append(embed_weight[sid])
        weights = torch.tensor(weights, dtype=torch.float32)
        weights = weights / weights.sum()
        s4_embed = sum(w * e for w, e in zip(weights, embeds))

        strategies[test_sid] = {
            'nearest': s1_embed,
            'average': s2_embed,
            'zero': s3_embed,
            'interpolate': s4_embed,
        }

    return strategies


# ================================================================
# Part 3: Evaluate on Weather Model Forecasts
# ================================================================
def extract_24ch_from_nc(ds):
    """Extract 24 channels from NC dataset with unit conversions."""
    data = {}
    data['u10'] = ds['u10'].values.astype(np.float32)
    data['v10'] = ds['v10'].values.astype(np.float32)
    data['t2m'] = ds['t2'].values.astype(np.float32) - 273.15
    data['msl'] = ds['msl'].values.astype(np.float32) / 100.0

    levels = ds['level'].values
    level_to_idx = {int(lev): i for i, lev in enumerate(levels)}
    for var in ['z', 'u', 'v']:
        for lev in UPPER_LEVELS:
            li = level_to_idx[lev]
            data[f'{var}_{lev}'] = ds[var].values[:, li, :, :].astype(np.float32)
    for lev in UPPER_LEVELS:
        li = level_to_idx[lev]
        data[f't_{lev}'] = ds['t'].values[:, li, :, :].astype(np.float32) - 273.15

    return data


def evaluate_cross_station(model, strategies, device):
    """Evaluate test stations on weather model forecasts."""
    print("\n" + "=" * 60)
    print("Part 3: Evaluate on weather model forecasts")
    print("=" * 60)

    # Load normalization
    with open(os.path.join(NORM_DIR, 'era5_stats_24ch.json'), encoding='utf-8') as f:
        era5_stats = json.load(f)
    era5_mean = np.array(era5_stats['mean'], dtype=np.float32)
    era5_std = np.array(era5_stats['std'], dtype=np.float32)
    with open(os.path.join(NORM_DIR, 'target_stats.json')) as f:
        ts = json.load(f)
    ta_mean, ta_std = ts['Ta']['mean'], ts['Ta']['std']

    # Load observations
    obs_df = pd.read_csv(OBS_PATH, encoding='utf-8-sig')
    obs_df['time'] = pd.to_datetime(obs_df['time']) - pd.Timedelta(hours=8)
    obs_df = obs_df.set_index('time').sort_index()

    # Get grid info from sample file
    sample_files = sorted([f for f in os.listdir(os.path.join(NC_DIR, 'pangu'))
                          if f.endswith('.nc')])
    sample_ds = xr.open_dataset(os.path.join(NC_DIR, 'pangu', sample_files[0]))
    lats = sample_ds['latitude'].values
    lons = sample_ds['longitude'].values
    sample_ds.close()

    # Station grid mapping
    station_grid = {}
    for sname in TEST_STATION_NAMES:
        slat, slon = STATION_COORDS[sname]
        lat_idx = int(np.argmin(np.abs(lats - slat)))
        lon_idx = int(np.argmin(np.abs(lons - slon)))
        r0, r1 = max(0, lat_idx-2), min(len(lats), lat_idx+3)
        c0, c1 = max(0, lon_idx-2), min(len(lons), lon_idx+3)
        station_grid[sname] = {
            'lat_idx': lat_idx, 'lon_idx': lon_idx,
            'row_slice': (r0, r1), 'col_slice': (c0, c1),
        }

    strategy_names = ['nearest', 'average', 'zero', 'interpolate']
    all_records = []

    # Process all NC files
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

            for nc_path in nc_files:
                ds = xr.open_dataset(nc_path)
                times = pd.DatetimeIndex(ds['time'].values)
                data_dict = extract_24ch_from_nc(ds)

                # Build 24ch array
                n_time = len(times)
                arr = np.zeros((n_time, len(lats), len(lons), 24), dtype=np.float32)
                for i, ch in enumerate(CHANNEL_24_NAMES):
                    arr[:, :, :, i] = data_dict[ch]

                # Raw t2m for baseline
                t2m_raw = data_dict['t2m']
                init_time = times[0]

                for test_sid in TEST_STATION_IDS:
                    sname = STATION_NAMES[test_sid]
                    info = station_grid[sname]
                    li, lo = info['lat_idx'], info['lon_idx']
                    r0, r1 = info['row_slice']
                    c0, c1 = info['col_slice']

                    # Baseline prediction
                    baseline = t2m_raw[:, li, lo]

                    # Extract patches
                    patches = arr[:, r0:r1, c0:c1, :]
                    if patches.shape[1] < 5 or patches.shape[2] < 5:
                        padded = np.zeros((n_time, 5, 5, 24), dtype=np.float32)
                        padded[:, :patches.shape[1], :patches.shape[2], :] = patches
                        patches = padded

                    # Normalize patches
                    patches_norm = (patches - era5_mean) / era5_std
                    X = torch.from_numpy(
                        patches_norm.transpose(0, 3, 1, 2)
                    ).float().to(device)

                    # Run each strategy
                    strategy_preds = {}
                    for strat_name in strategy_names:
                        # Inject strategy embedding
                        embed = strategies[test_sid][strat_name].to(device)
                        model.station_embed.weight.data[test_sid] = embed

                        sid_tensor = torch.full((n_time,), test_sid,
                                               dtype=torch.long, device=device)
                        with torch.no_grad():
                            pred_norm = model(X, sid_tensor).cpu().numpy()
                        pred_degC = pred_norm * ta_std + ta_mean
                        strategy_preds[strat_name] = pred_degC

                    # Match with observations
                    for t_idx, vtime in enumerate(times):
                        lead_hours = (vtime - init_time).total_seconds() / 3600.0
                        obs_col = f'{sname}_Ta'
                        obs_val = np.nan
                        if obs_col in obs_df.columns:
                            tdiff = abs(obs_df.index - vtime)
                            mi = tdiff.argmin()
                            if tdiff[mi] <= pd.Timedelta(minutes=30):
                                obs_val = obs_df.iloc[mi][obs_col]

                        rec = {
                            'model': wmodel, 'season': season_name,
                            'init_time': str(init_time),
                            'valid_time': str(vtime),
                            'lead_hours': lead_hours,
                            'station': sname, 'station_id': test_sid,
                            'obs_Ta': obs_val,
                            'baseline': float(baseline[t_idx]),
                        }
                        for strat_name in strategy_names:
                            rec[f'sdnet_{strat_name}'] = float(
                                strategy_preds[strat_name][t_idx])
                        all_records.append(rec)

                ds.close()

        print(f"  {wmodel}: done")

    df = pd.DataFrame(all_records)
    df.to_csv(os.path.join(RESULTS_DIR, 'cross_station_predictions.csv'),
              index=False, encoding='utf-8-sig')
    print(f"  Total: {len(df)} predictions")
    return df


# ================================================================
# Part 4: Evaluation and Results
# ================================================================
def compute_metrics(pred, true):
    valid = ~np.isnan(pred) & ~np.isnan(true)
    if valid.sum() < 2:
        return {'rmse': np.nan, 'mae': np.nan, 'r2': np.nan, 'n': 0}
    p, t = pred[valid], true[valid]
    rmse = float(np.sqrt(np.mean((p - t) ** 2)))
    mae = float(np.mean(np.abs(p - t)))
    ss_res = np.sum((t - p) ** 2)
    ss_tot = np.sum((t - np.mean(t)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 1e-8 else np.nan
    return {'rmse': rmse, 'mae': mae, 'r2': r2, 'n': int(valid.sum())}


def print_results(df):
    """Print comprehensive evaluation results."""
    print("\n" + "=" * 70)
    print("CROSS-STATION EVALUATION RESULTS")
    print("=" * 70)

    df_eval = df.dropna(subset=['obs_Ta']).copy()
    print(f"Evaluating on {len(df_eval)} prediction-observation pairs")

    configs = {
        'Baseline': 'baseline',
        'S1(Nearest)': 'sdnet_nearest',
        'S2(Average)': 'sdnet_average',
        'S3(Zero)': 'sdnet_zero',
        'S4(Interpolate)': 'sdnet_interpolate',
    }

    # --- Per station ---
    print("\n--- Per Station (Main Result Table) ---")
    table_rows = []
    for sname in TEST_STATION_NAMES:
        sub = df_eval[df_eval['station'] == sname]
        if len(sub) == 0:
            continue
        base_m = compute_metrics(sub['baseline'].values, sub['obs_Ta'].values)
        row = {'station': sname, 'N': base_m['n'],
               'Baseline_rmse': base_m['rmse'], 'Baseline_mae': base_m['mae']}

        for cname, col in configs.items():
            if cname == 'Baseline':
                continue
            m = compute_metrics(sub[col].values, sub['obs_Ta'].values)
            improve = (base_m['rmse'] - m['rmse']) / base_m['rmse'] * 100 \
                if base_m['rmse'] > 0 else 0
            row[f'{cname}_rmse'] = m['rmse']
            row[f'{cname}_improve'] = improve

        table_rows.append(row)

    # Print table
    print(f"\n{'Station':<8} {'N':>5} {'Baseline':>10}", end='')
    for cname in list(configs.keys())[1:]:
        print(f" {cname:>16}", end='')
    print()
    print("-" * 80)

    for row in table_rows:
        print(f"{row['station']:<8} {row['N']:>5} {row['Baseline_rmse']:>8.2f}°C", end='')
        for cname in list(configs.keys())[1:]:
            rmse = row[f'{cname}_rmse']
            imp = row[f'{cname}_improve']
            print(f"  {rmse:>6.2f}({imp:+.1f}%)", end='')
        print()

    # Average
    print(f"{'Average':<8} {'':>5}", end='')
    avg_base = np.mean([r['Baseline_rmse'] for r in table_rows])
    print(f" {avg_base:>8.2f}°C", end='')
    for cname in list(configs.keys())[1:]:
        avg_rmse = np.mean([r[f'{cname}_rmse'] for r in table_rows])
        avg_imp = (avg_base - avg_rmse) / avg_base * 100
        print(f"  {avg_rmse:>6.2f}({avg_imp:+.1f}%)", end='')
    print()

    # --- Overall by config ---
    print("\n--- Overall ---")
    overall = []
    for cname, col in configs.items():
        m = compute_metrics(df_eval[col].values, df_eval['obs_Ta'].values)
        print(f"  {cname:<18} RMSE={m['rmse']:.3f}  MAE={m['mae']:.3f}  R²={m['r2']:.4f}")
        overall.append({'config': cname, **m})

    # --- By weather model ---
    print("\n--- By Weather Model ---")
    for wmodel in WEATHER_MODELS:
        sub = df_eval[df_eval['model'] == wmodel]
        print(f"\n  {wmodel}:")
        for cname, col in configs.items():
            m = compute_metrics(sub[col].values, sub['obs_Ta'].values)
            print(f"    {cname:<18} RMSE={m['rmse']:.3f}")

    # --- By season ---
    print("\n--- By Season ---")
    for season in ['winter', 'summer']:
        sub = df_eval[df_eval['season'] == season]
        print(f"\n  {season}:")
        for cname, col in configs.items():
            m = compute_metrics(sub[col].values, sub['obs_Ta'].values)
            print(f"    {cname:<18} RMSE={m['rmse']:.3f}")

    # --- By lead time group ---
    print("\n--- By Lead Time ---")
    for lt_name, (lo, hi) in [('short', (0, 48)), ('medium', (48, 120)), ('long', (120, 240))]:
        sub = df_eval[(df_eval['lead_hours'] >= lo) & (df_eval['lead_hours'] < hi)]
        if len(sub) == 0:
            continue
        print(f"\n  {lt_name} ({lo}-{hi}h, {len(sub)} samples):")
        for cname, col in configs.items():
            m = compute_metrics(sub[col].values, sub['obs_Ta'].values)
            print(f"    {cname:<18} RMSE={m['rmse']:.3f}")

    # Save results
    pd.DataFrame(overall).to_csv(
        os.path.join(RESULTS_DIR, 'overall.csv'), index=False)
    pd.DataFrame(table_rows).to_csv(
        os.path.join(RESULTS_DIR, 'per_station_table.csv'), index=False)

    print(f"\nResults saved to {RESULTS_DIR}")


# ================================================================
# Main
# ================================================================
def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    t0 = time.time()

    # Part 1: Train
    model = filter_and_train(device)

    # Part 2: Embedding strategies
    strategies = compute_strategy_embeddings(model)

    # Part 3: Evaluate
    df = evaluate_cross_station(model, strategies, device)

    # Part 4: Results
    print_results(df)

    print(f"\nTotal time: {time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()
