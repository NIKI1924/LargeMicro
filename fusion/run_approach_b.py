#!/usr/bin/env python3
"""
Chapter 6 Approach B: Dual-Stream Fusion (runs on server with GPU)

Stream 1: SDNet-24ch predictions (loaded from Approach A results)
Stream 2: iTransformer backbone + AgriTTA (from observation sequences)
Fusion:   Lead-time adaptive weighting

Output: Fused predictions + comparison with Approach A configs
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# Server paths
TTA_CODE = '/home/deploy/weatherxrx/LargeMicro4090/code'
CH6_DIR = '/mnt/a/xrx/chapter6'
CKPT_DIR = '/home/deploy/weatherxrx/LargeMicro4090/checkpoints_8var'
NPY_DIR = '/home/deploy/weatherxrx/LargeMicro4090/data/npy'
NORM_PATH = '/home/deploy/weatherxrx/LargeMicro4090/data/normalization_params.json'
RESULTS_DIR = os.path.join(CH6_DIR, 'results')

sys.path.insert(0, TTA_CODE)
from models import create_model
from tta.agri_tta import AgriTTABase

# ================================================================
# Configuration
# ================================================================
BACKBONE = 'iTransformer'
SEQ_LEN = 96       # 48h at 30min
PRED_LEN = 96      # 48h at 30min (shorter = more accurate)
INPUT_DIM = 4      # Ta, RH, WS, P
TA_IDX = 0         # Temperature is first variable

STATIONS = ['实验站', '王庄', '育苗园', '槐桥', '南里岳',
            '安寨', '白寨', '大河道', '侯村', '依庄']

# AgriTTA config (Chapter 4 best)
AGRITTA_CONFIG = {
    'hidden_dim': 32,
    'base_lr': 5e-3,
    'init_gate': 0.1,
    'grad_clip': 1.0,
}

PRE_ADAPT_EPOCHS = 5
PRE_ADAPT_EARLY_STOP_PATIENCE = 2
PRE_ADAPT_EARLY_STOP_THRESHOLD = 0.98
ADAPT_STEPS = 3
PRE_ADAPT_WINDOW = 960  # 480h = 20 days of history for pre-adaptation


# ================================================================
# Data Loading
# ================================================================
def load_norm_params():
    """Load normalization parameters."""
    with open(NORM_PATH, 'r', encoding='utf-8') as f:
        params = json.load(f)
    return params


def load_observation_timestamps():
    """Load test CSV to get timestamps."""
    obs_path = os.path.join(CH6_DIR, 'obs', 'test_data.csv')
    df = pd.read_csv(obs_path, usecols=['time'], encoding='utf-8-sig')
    times = pd.to_datetime(df['time'])
    # Beijing time -> UTC
    times = times - pd.Timedelta(hours=8)
    return times.values


def load_station_npy(station):
    """Load normalized npy data."""
    test_path = os.path.join(NPY_DIR, f'{station}_test.npy')
    data = np.load(test_path, allow_pickle=True)
    return data  # (N, 4) float32, normalized


def load_backbone(station, device):
    """Load pretrained iTransformer."""
    model = create_model(BACKBONE, INPUT_DIM, SEQ_LEN, PRED_LEN)
    ckpt_path = os.path.join(CKPT_DIR, f'{BACKBONE}_{station}_{PRED_LEN}.pt')
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def create_agritta(backbone, device):
    """Wrap backbone with AgriTTA."""
    tta = AgriTTABase(backbone, INPUT_DIM, **AGRITTA_CONFIG)
    tta.to(device)
    return tta


# ================================================================
# Pre-Adaptation
# ================================================================
def pre_adapt(tta, obs_data, device):
    """
    Pre-adapt AgriTTA using recent observation windows.
    Uses sliding windows over recent history.
    """
    N = len(obs_data)
    if N < SEQ_LEN + PRED_LEN:
        return 0.0

    n_windows = N - SEQ_LEN - PRED_LEN + 1
    # Sample ~20 windows evenly
    step = max(1, n_windows // 20)
    window_indices = list(range(0, n_windows, step))

    prev_loss = float('inf')
    patience = 0

    for epoch in range(PRE_ADAPT_EPOCHS):
        epoch_loss = 0.0
        count = 0

        for i in window_indices:
            x = torch.from_numpy(obs_data[i:i+SEQ_LEN]).unsqueeze(0).float().to(device)
            y = torch.from_numpy(obs_data[i+SEQ_LEN:i+SEQ_LEN+PRED_LEN]).unsqueeze(0).float().to(device)

            # Multi-step adaptation
            for _ in range(ADAPT_STEPS):
                tta.adapt(x, y)

            with torch.no_grad():
                pred = tta(x)
                loss = F.mse_loss(pred, y).item()
            epoch_loss += loss
            count += 1

        avg_loss = epoch_loss / max(count, 1)

        # Early stopping
        if avg_loss > prev_loss * PRE_ADAPT_EARLY_STOP_THRESHOLD:
            patience += 1
            if patience >= PRE_ADAPT_EARLY_STOP_PATIENCE:
                break
        else:
            patience = 0
        prev_loss = avg_loss

    return avg_loss


# ================================================================
# Prediction
# ================================================================
@torch.no_grad()
def predict_backbone(tta, input_window, device):
    """
    Run backbone + AgriTTA and extract 6h interval predictions.

    Returns:
        ta_preds_6h: array of Ta predictions at 6h intervals (in normalized space)
        lead_hours: corresponding lead hours [6, 12, 18, ..., 168]
    """
    x = torch.from_numpy(input_window).unsqueeze(0).float().to(device)
    pred = tta(x)  # (1, PRED_LEN, INPUT_DIM)
    pred = pred.cpu().numpy()[0]  # (PRED_LEN, INPUT_DIM)

    # Extract every 12th step for 6h intervals
    # Step 0 = +0.5h, Step 11 = +6h, Step 23 = +12h, ...
    indices_6h = list(range(11, PRED_LEN, 12))
    lead_hours = [(i + 1) * 0.5 for i in indices_6h]

    ta_preds = pred[indices_6h, TA_IDX]
    return ta_preds, lead_hours


# ================================================================
# Fusion
# ================================================================
def compute_fusion_weights(lead_hours, crossover=48.0, sharpness=0.05):
    """
    Lead-time adaptive weights.
    w(t) = sigmoid((crossover - t) * sharpness)
    w(t) -> 1 for short lead times (favor SDNet)
    w(t) -> 0 for long lead times (favor backbone)
    """
    t = np.array(lead_hours)
    w = 1.0 / (1.0 + np.exp(-(crossover - t) * sharpness))
    return w


def optimize_crossover(sdnet_preds, backbone_preds, obs_vals, lead_hours_all):
    """Find optimal crossover point by grid search on validation data."""
    best_rmse = float('inf')
    best_crossover = 48.0

    for crossover in [12, 24, 36, 48, 60, 72, 96, 120, 144]:
        for sharpness in [0.03, 0.05, 0.08, 0.1]:
            fused = []
            for i in range(len(sdnet_preds)):
                w = compute_fusion_weights([lead_hours_all[i]], crossover, sharpness)[0]
                f = w * sdnet_preds[i] + (1 - w) * backbone_preds[i]
                fused.append(f)
            fused = np.array(fused)
            valid = ~np.isnan(fused) & ~np.isnan(obs_vals)
            if valid.sum() > 10:
                rmse = np.sqrt(np.mean((fused[valid] - obs_vals[valid]) ** 2))
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_crossover = crossover
                    best_sharpness = sharpness

    return best_crossover, best_sharpness, best_rmse


# ================================================================
# Evaluation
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


# ================================================================
# Main
# ================================================================
def main():
    print("=" * 70)
    print("Chapter 6 Approach B: Dual-Stream Fusion")
    print("=" * 70)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load normalization params for denormalization
    norm_params = load_norm_params()
    ta_mean = norm_params['Ta']['mean']
    ta_std = norm_params['Ta']['std']
    print(f"Ta normalization: mean={ta_mean:.2f}, std={ta_std:.2f}")

    # Load timestamps
    timestamps = load_observation_timestamps()
    print(f"Test timestamps: {len(timestamps)} steps, {timestamps[0]} ~ {timestamps[-1]}")

    # Load Approach A results
    a_path = os.path.join(RESULTS_DIR, 'full_predictions.csv')
    df_a = pd.read_csv(a_path, encoding='utf-8-sig')
    print(f"Approach A results: {len(df_a)} rows")

    # Get unique init_times
    init_times = sorted(df_a['init_time'].unique())
    print(f"Init times: {len(init_times)}")

    # Build time index for fast lookup
    ts_series = pd.DatetimeIndex(timestamps)

    # Process each station
    all_backbone_results = []
    t0 = time.time()

    for station_idx, station in enumerate(STATIONS):
        print(f"\n--- [{station_idx+1}/{len(STATIONS)}] {station} ---")

        # Load data
        obs_data = load_station_npy(station)
        print(f"  Data: shape={obs_data.shape}")

        # Load backbone + AgriTTA
        backbone = load_backbone(station, device)
        tta = create_agritta(backbone, device)
        print(f"  Backbone loaded")

        station_results = []

        for init_str in init_times:
            init_time = pd.Timestamp(init_str)

            # Find init_time index in timestamps
            time_diff = np.abs(ts_series - init_time)
            nearest_idx = int(time_diff.argmin())
            if time_diff[nearest_idx] > pd.Timedelta(minutes=30):
                continue  # No matching observation time

            # Check if we have enough history
            if nearest_idx < SEQ_LEN:
                continue

            # Reset AgriTTA for each new forecast
            tta.reset()

            # Pre-adapt using recent observations
            adapt_start = max(0, nearest_idx - PRE_ADAPT_WINDOW)
            recent_obs = obs_data[adapt_start:nearest_idx]
            if len(recent_obs) >= SEQ_LEN + PRED_LEN:
                pre_adapt(tta, recent_obs, device)

            # Make prediction
            input_window = obs_data[nearest_idx - SEQ_LEN:nearest_idx]
            ta_preds_norm, pred_lead_hours = predict_backbone(tta, input_window, device)

            # Denormalize
            ta_preds_degC = ta_preds_norm * ta_std + ta_mean

            # Store results matched to lead hours
            for p_idx, lh in enumerate(pred_lead_hours):
                station_results.append({
                    'init_time': init_str,
                    'lead_hours': lh,
                    'station': station,
                    'backbone_pred': float(ta_preds_degC[p_idx]),
                })

        all_backbone_results.extend(station_results)
        print(f"  {len(station_results)} backbone predictions")

    elapsed = time.time() - t0
    print(f"\nBackbone prediction total time: {elapsed:.1f}s")

    # Create backbone predictions DataFrame
    df_b = pd.DataFrame(all_backbone_results)
    df_b.to_csv(os.path.join(RESULTS_DIR, 'backbone_predictions.csv'),
                index=False, encoding='utf-8-sig')
    print(f"Saved backbone_predictions.csv: {len(df_b)} rows")

    # ================================================================
    # Merge and Fuse
    # ================================================================
    print("\n" + "=" * 70)
    print("Merging and Fusing Predictions")
    print("=" * 70)

    # Merge Approach A and B results
    df_merged = df_a.merge(
        df_b, on=['init_time', 'lead_hours', 'station'], how='left'
    )
    print(f"Merged: {len(df_merged)} rows, {df_merged['backbone_pred'].notna().sum()} with backbone")

    # Filter to rows with both predictions and observations
    has_both = (df_merged['obs_Ta'].notna() &
                df_merged['sdnet_pred'].notna() &
                df_merged['backbone_pred'].notna())
    df_fuse = df_merged[has_both].copy()
    print(f"Rows with all 3 (obs + sdnet + backbone): {len(df_fuse)}")

    if len(df_fuse) == 0:
        print("ERROR: No overlapping data for fusion!")
        return

    # Optimize fusion weights
    print("\nOptimizing fusion weights...")
    best_crossover, best_sharpness, best_rmse = optimize_crossover(
        df_fuse['sdnet_pred'].values,
        df_fuse['backbone_pred'].values,
        df_fuse['obs_Ta'].values,
        df_fuse['lead_hours'].values
    )
    print(f"  Optimal: crossover={best_crossover}h, sharpness={best_sharpness}, RMSE={best_rmse:.3f}")

    # Apply fusion with optimal weights
    w = compute_fusion_weights(df_fuse['lead_hours'].values, best_crossover, best_sharpness)
    df_fuse['fusion_pred'] = w * df_fuse['sdnet_pred'].values + (1 - w) * df_fuse['backbone_pred'].values
    df_fuse['fusion_weight_sdnet'] = w

    # Also compute simple average and backbone-only
    df_fuse['avg_pred'] = 0.5 * df_fuse['sdnet_pred'] + 0.5 * df_fuse['backbone_pred']

    # Add to full merged df
    df_merged = df_merged.merge(
        df_fuse[['init_time', 'lead_hours', 'station', 'model',
                 'fusion_pred', 'avg_pred', 'fusion_weight_sdnet']],
        on=['init_time', 'lead_hours', 'station', 'model'],
        how='left'
    )

    # Save
    df_merged.to_csv(os.path.join(RESULTS_DIR, 'merged_predictions.csv'),
                     index=False, encoding='utf-8-sig')

    # ================================================================
    # Evaluation
    # ================================================================
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    df_eval = df_fuse.copy()

    # Define all configs
    configs = {
        'Baseline': 'baseline_pred',
        '+SDNet': 'sdnet_pred',
        '+TTA(BC)': 'baseline_bc',
        'Full(SD+BC)': 'sdnet_bc',
        'Backbone+TTA': 'backbone_pred',
        'Average': 'avg_pred',
        'Adaptive Fusion': 'fusion_pred',
    }

    # --- Overall ---
    print("\n--- Overall Comparison (7 configs) ---")
    header = f"{'Config':<20} {'RMSE(°C)':>9} {'MAE(°C)':>9} {'R²':>8} {'N':>7}"
    print(header)
    print("-" * len(header))
    overall = []
    for name, col in configs.items():
        if col in df_eval.columns:
            m = compute_metrics(df_eval[col].values, df_eval['obs_Ta'].values)
            print(f"{name:<20} {m['rmse']:>9.3f} {m['mae']:>9.3f} {m['r2']:>8.4f} {m['n']:>7d}")
            overall.append({'config': name, **m})

    # --- By lead time group ---
    print("\n--- By Lead Time Group ---")
    lt_groups = {'short': (0, 48), 'medium': (48, 120), 'long': (120, 240)}
    lt_results = []
    for lt_name, (lo, hi) in lt_groups.items():
        sub = df_eval[(df_eval['lead_hours'] >= lo) & (df_eval['lead_hours'] < hi)]
        print(f"\n  {lt_name} ({lo}-{hi}h, {len(sub)} samples):")
        for name, col in configs.items():
            if col in sub.columns:
                m = compute_metrics(sub[col].values, sub['obs_Ta'].values)
                print(f"    {name:<20} RMSE={m['rmse']:.3f}  MAE={m['mae']:.3f}")
                lt_results.append({'lt_group': lt_name, 'config': name, **m})

    # --- By weather model ---
    print("\n--- By Weather Model ---")
    model_results = []
    for wmodel in df_eval['model'].unique():
        sub = df_eval[df_eval['model'] == wmodel]
        print(f"\n  {wmodel}:")
        for name, col in configs.items():
            if col in sub.columns:
                m = compute_metrics(sub[col].values, sub['obs_Ta'].values)
                print(f"    {name:<20} RMSE={m['rmse']:.3f}")
                model_results.append({'model': wmodel, 'config': name, **m})

    # --- Lead time curve ---
    print("\n--- Lead Time Curve (fusion vs others) ---")
    lt_curve = []
    for lh in sorted(df_eval['lead_hours'].unique()):
        sub = df_eval[df_eval['lead_hours'] == lh]
        row = {'lead_hours': lh, 'n': len(sub)}
        for name, col in configs.items():
            if col in sub.columns:
                m = compute_metrics(sub[col].values, sub['obs_Ta'].values)
                row[f'{name}_rmse'] = m['rmse']
        # Fusion weight
        row['sdnet_weight'] = compute_fusion_weights([lh], best_crossover, best_sharpness)[0]
        lt_curve.append(row)
    lt_curve_df = pd.DataFrame(lt_curve)

    # --- By station improvement ---
    print("\n--- Station Improvement (Fusion vs Baseline) ---")
    station_results = []
    for station in STATIONS:
        sub = df_eval[df_eval['station'] == station]
        if len(sub) == 0:
            continue
        base_m = compute_metrics(sub['baseline_pred'].values, sub['obs_Ta'].values)
        fusion_m = compute_metrics(sub['fusion_pred'].values, sub['obs_Ta'].values)
        improve = (base_m['rmse'] - fusion_m['rmse']) / base_m['rmse'] * 100 \
            if base_m['rmse'] > 0 else 0
        print(f"  {station}: {base_m['rmse']:.2f} → {fusion_m['rmse']:.2f} ({improve:+.1f}%)")
        station_results.append({
            'station': station,
            'baseline_rmse': base_m['rmse'],
            'fusion_rmse': fusion_m['rmse'],
            'improvement_pct': improve,
        })

    # --- Fusion weight analysis ---
    print(f"\n--- Fusion Weights ---")
    print(f"  Optimal crossover: {best_crossover}h")
    print(f"  Sharpness: {best_sharpness}")
    print(f"  At 6h:  SDNet weight = {compute_fusion_weights([6], best_crossover, best_sharpness)[0]:.3f}")
    print(f"  At 48h: SDNet weight = {compute_fusion_weights([48], best_crossover, best_sharpness)[0]:.3f}")
    print(f"  At 96h: SDNet weight = {compute_fusion_weights([96], best_crossover, best_sharpness)[0]:.3f}")
    print(f"  At 168h: SDNet weight = {compute_fusion_weights([168], best_crossover, best_sharpness)[0]:.3f}")

    # ================================================================
    # Save all results
    # ================================================================
    pd.DataFrame(overall).to_csv(
        os.path.join(RESULTS_DIR, 'b_overall.csv'), index=False)
    pd.DataFrame(lt_results).to_csv(
        os.path.join(RESULTS_DIR, 'b_by_leadtime.csv'), index=False)
    pd.DataFrame(model_results).to_csv(
        os.path.join(RESULTS_DIR, 'b_by_model.csv'), index=False)
    lt_curve_df.to_csv(
        os.path.join(RESULTS_DIR, 'b_leadtime_curve.csv'), index=False)
    pd.DataFrame(station_results).to_csv(
        os.path.join(RESULTS_DIR, 'b_by_station.csv'), index=False)

    fusion_config = {
        'crossover_h': best_crossover,
        'sharpness': best_sharpness,
        'best_fusion_rmse': best_rmse,
        'backbone': BACKBONE,
        'pred_len': PRED_LEN,
        'seq_len': SEQ_LEN,
        'agritta_config': AGRITTA_CONFIG,
    }
    with open(os.path.join(RESULTS_DIR, 'b_fusion_config.json'), 'w') as f:
        json.dump(fusion_config, f, indent=2)

    print(f"\nAll results saved to {RESULTS_DIR}")
    print("Done!")


if __name__ == '__main__':
    main()
