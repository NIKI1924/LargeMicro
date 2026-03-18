#!/usr/bin/env python3
"""
TTA实验运行脚本
对比 Baseline / RevIN / TAFAS / DynaTTA / AgriTTABase
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, '/home/deploy/weatherxrx/LargeMicro4090/code')

from config import CHECKPOINT_DIR, VARIABLES, LOOKBACK
from models import create_model
from data_loader import QuZhouDataset
from torch.utils.data import DataLoader
from tta import RevINWrapper, TAFAS, DynaTTA, AgriTTABase
from tta.utils import (collect_predictions, collect_predictions_online,
                       evaluate_predictions, evaluate_with_denorm, load_norm_params)

# 所有支持的方法及其是否为在线方法
ONLINE_METHODS = {'TAFAS', 'DynaTTA', 'AgriTTABase'}


def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_pretrained_model(model_name, station, horizon, device):
    input_dim = len(VARIABLES)
    model = create_model(model_name, input_dim=input_dim, seq_len=LOOKBACK, pred_len=horizon)
    ckpt_path = os.path.join(CHECKPOINT_DIR, f'{model_name}_{station}_{horizon}.pt')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def get_test_loader(station, horizon, cfg):
    npy_dir = cfg['data']['npy_dir']
    test_path = os.path.join(npy_dir, f'{station}_test.npy')
    dataset = QuZhouDataset(test_path, LOOKBACK, horizon)
    return DataLoader(dataset, batch_size=cfg['experiment']['batch_size'],
                      shuffle=False, num_workers=0, pin_memory=True)


def get_method_params(cfg, method_name):
    for m in cfg.get('tta_methods', []):
        if m['name'] == method_name:
            return m.get('params', {})
    return {}


def build_tta_model(method, base_model, cfg, device):
    if method == 'None':
        return base_model, False

    elif method == 'RevIN':
        model = RevINWrapper(
            base_model, num_features=len(VARIABLES), affine=False, eps=1e-5
        ).to(device)
        return model, False

    elif method == 'TAFAS':
        p = get_method_params(cfg, 'TAFAS')
        model = TAFAS(
            base_model, input_dim=len(VARIABLES),
            hidden_dim=p.get('hidden_dim', 32),
            lr=p.get('lr', 1e-3),
            init_gate=p.get('init_gate', 0.01),
            adapt_steps=p.get('adapt_steps', 1),
            grad_clip=p.get('grad_clip', 1.0),
        ).to(device)
        return model, True

    elif method == 'DynaTTA':
        p = get_method_params(cfg, 'DynaTTA')
        model = DynaTTA(
            base_model, input_dim=len(VARIABLES),
            hidden_dim=p.get('hidden_dim', 32),
            base_lr=p.get('base_lr', 1e-3),
            init_gate=p.get('init_gate', 0.01),
            adapt_steps=p.get('adapt_steps', 1),
            grad_clip=p.get('grad_clip', 1.0),
            window_size=p.get('window_size', 48),
            warmup_steps=p.get('warmup_steps', 2),
            lr_scale=p.get('lr_scale', 2.0),
            gate_scale=p.get('gate_scale', 5.0),
            threshold=p.get('threshold', 0.3),
        ).to(device)
        return model, True

    elif method == 'AgriTTABase':
        p = get_method_params(cfg, 'AgriTTABase')
        model = AgriTTABase(
            base_model, input_dim=len(VARIABLES),
            hidden_dim=p.get('hidden_dim', 32),
            base_lr=p.get('base_lr', 1e-3),
            init_gate=p.get('init_gate', 0.01),
            grad_clip=p.get('grad_clip', 1.0),
            window_size=p.get('window_size', 48),
            warmup_steps=p.get('warmup_steps', 2),
            lr_scale=p.get('lr_scale', 2.0),
            gate_scale=p.get('gate_scale', 5.0),
            threshold=p.get('threshold', 0.3),
            default_period=p.get('default_period', 48),
            lambda_huber=p.get('lambda_huber', 1.0),
            lambda_freq=p.get('lambda_freq', 0.1),
            lambda_physics=p.get('lambda_physics', 0.05),
            huber_delta=p.get('huber_delta', 1.0),
            freq_k=p.get('freq_k', 12),
        ).to(device)
        return model, True

    else:
        raise ValueError(f"Unknown TTA method: {method}")


def run_single_experiment(model_name, station, horizon, method, cfg, device, norm_params):
    t0 = time.time()

    base_model = load_pretrained_model(model_name, station, horizon, device)
    model, is_online = build_tta_model(method, base_model, cfg, device)

    test_loader = get_test_loader(station, horizon, cfg)

    if is_online:
        adapt_every = get_method_params(cfg, method).get('adapt_every', 1)
        preds, targets = collect_predictions_online(
            model, test_loader, device, adapt_every=adapt_every
        )
    else:
        preds, targets = collect_predictions(model, test_loader, device)

    metrics_norm = evaluate_predictions(preds, targets, target_var_idx=0)
    metrics_real = evaluate_with_denorm(
        preds, targets, norm_params,
        target_var=cfg['data']['target_var'],
        target_var_idx=cfg['data']['target_var_idx']
    )

    elapsed = time.time() - t0

    result = {
        'model': model_name, 'station': station,
        'horizon': horizon, 'method': method,
        'MSE_norm': metrics_norm['MSE'], 'MAE_norm': metrics_norm['MAE'],
        'RMSE_norm': metrics_norm['RMSE'], 'R2_norm': metrics_norm['R2'],
        'MSE_real': metrics_real['MSE'], 'MAE_real': metrics_real['MAE'],
        'RMSE_real': metrics_real['RMSE'], 'R2_real': metrics_real['R2'],
        'time': elapsed
    }

    if hasattr(model, 'get_adapt_stats'):
        for k, v in model.get_adapt_stats().items():
            result[k] = v

    del model, base_model
    torch.cuda.empty_cache()
    return result


def format_extra(result):
    method = result['method']
    parts = []
    if method in ('TAFAS', 'DynaTTA', 'AgriTTABase'):
        if 'input_gate' in result:
            parts.append(f"g_in={result['input_gate']:.4f} g_out={result['output_gate']:.4f}")
    if method in ('DynaTTA', 'AgriTTABase'):
        if 'avg_shift' in result:
            parts.append(f"shift={result['avg_shift']:.4f}")
        if 'avg_lr' in result:
            parts.append(f"lr={result['avg_lr']:.2e}")
    if method == 'AgriTTABase':
        if 'detected_period' in result:
            parts.append(f"T={result['detected_period']}")
        if 'avg_l_freq' in result:
            parts.append(f"l_f={result['avg_l_freq']:.4f}")
    return " | " + " ".join(parts) if parts else ""


def main():
    parser = argparse.ArgumentParser(description='TTA Experiment Runner')
    parser.add_argument('--config', type=str,
                        default='/home/deploy/weatherxrx/LargeMicro4090/code/configs/tta_config.yaml')
    parser.add_argument('--models', type=str, nargs='+', default=None)
    parser.add_argument('--stations', type=str, nargs='+', default=None)
    parser.add_argument('--horizons', type=int, nargs='+', default=None)
    parser.add_argument('--methods', type=str, nargs='+', default=None)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)

    models = args.models or cfg['models']['base_models']
    stations = args.stations or cfg['experiment']['stations']
    horizons = args.horizons or cfg['data']['horizons']
    methods = args.methods or [m['name'] for m in cfg['tta_methods']]
    device_str = args.device or cfg['experiment']['device']
    device = torch.device(device_str if torch.cuda.is_available() else 'cpu')

    norm_params = load_norm_params(cfg['data']['norm_params_path'])

    result_dir = cfg['data']['result_dir']
    os.makedirs(result_dir, exist_ok=True)
    output_path = args.output or os.path.join(result_dir, 'tta_results.csv')

    total = len(models) * len(stations) * len(horizons) * len(methods)
    print("=" * 70)
    print("TTA Experiment")
    print(f"Models:   {models}")
    print(f"Stations: {len(stations)} stations")
    print(f"Horizons: {horizons}")
    print(f"Methods:  {methods}")
    print(f"Device:   {device}")
    print(f"Total:    {total} experiments")
    print("=" * 70)
    sys.stdout.flush()

    results = []
    count = 0
    start_time = time.time()

    for model_name in models:
        for station in stations:
            for horizon in horizons:
                for method in methods:
                    count += 1
                    try:
                        result = run_single_experiment(
                            model_name, station, horizon, method,
                            cfg, device, norm_params
                        )
                        results.append(result)

                        elapsed_total = time.time() - start_time
                        avg = elapsed_total / count
                        eta = avg * (total - count) / 60
                        extra = format_extra(result)

                        print(f"[{count}/{total}] {model_name}_{station}_{horizon} | "
                              f"{method:<12} | "
                              f"MSE={result['MSE_norm']:.4f} R2={result['R2_norm']:.4f} | "
                              f"RMSE={result['RMSE_real']:.2f}C{extra} | "
                              f"{result['time']:.1f}s | ETA {eta:.1f}min")
                        sys.stdout.flush()

                    except Exception as e:
                        import traceback
                        print(f"[{count}/{total}] FAILED: {model_name}_{station}_{horizon}_{method}: {e}")
                        traceback.print_exc()
                        sys.stdout.flush()

    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\nResults saved to: {output_path}")

    if results:
        print("\n" + "=" * 70)
        print("Summary: Mean metrics across stations (normalized space)")
        print("=" * 70)
        summary = df.groupby(['model', 'horizon', 'method']).agg({
            'MSE_norm': 'mean', 'MAE_norm': 'mean',
            'R2_norm': 'mean', 'RMSE_real': 'mean',
        }).round(4)
        print(summary.to_string())

        # 方法间对比
        METHOD_ORDER = ['None', 'RevIN', 'TAFAS', 'DynaTTA', 'AgriTTABase']
        all_methods = sorted(df['method'].unique(),
                             key=lambda m: METHOD_ORDER.index(m) if m in METHOD_ORDER else 99)

        print("\n" + "=" * 70)
        print("Comparison across methods")
        print("=" * 70)
        for model_name in models:
            for horizon in horizons:
                parts = []
                for method in all_methods:
                    rows = df[(df['model'] == model_name) & (df['horizon'] == horizon) & (df['method'] == method)]
                    if len(rows) > 0:
                        mse = rows['MSE_norm'].mean()
                        r2 = rows['R2_norm'].mean()
                        rmse_real = rows['RMSE_real'].mean()
                        parts.append(f"{method}: MSE={mse:.4f} R2={r2:.4f} RMSE={rmse_real:.2f}C")
                if parts:
                    print(f"{model_name:<15} H={horizon:<4} | " + " | ".join(parts))

        # DynaTTA/AgriTTABase偏移统计
        for mname in ['DynaTTA', 'AgriTTABase']:
            mrows = df[df['method'] == mname]
            if len(mrows) > 0 and 'avg_shift' in mrows.columns:
                print(f"\n--- {mname} details ---")
                for model_name in models:
                    for horizon in horizons:
                        rows = mrows[(mrows['model'] == model_name) & (mrows['horizon'] == horizon)]
                        if len(rows) > 0:
                            extra_cols = []
                            extra_cols.append(f"avg_shift={rows['avg_shift'].mean():.4f}")
                            extra_cols.append(f"max_shift={rows['max_shift'].mean():.4f}")
                            extra_cols.append(f"avg_lr={rows['avg_lr'].mean():.2e}")
                            if 'detected_period' in rows.columns:
                                extra_cols.append(f"period={rows['detected_period'].mean():.0f}")
                            if 'avg_l_freq' in rows.columns:
                                extra_cols.append(f"l_freq={rows['avg_l_freq'].mean():.4f}")
                            print(f"  {model_name:<15} H={horizon:<4} | " + " | ".join(extra_cols))

        summary_path = os.path.join(result_dir, 'tta_summary.csv')
        summary.to_csv(summary_path, encoding='utf-8-sig')
        print(f"\nSummary saved to: {summary_path}")

    total_time = time.time() - start_time
    print(f"\nTotal time: {total_time / 60:.1f} min")


if __name__ == '__main__':
    main()
