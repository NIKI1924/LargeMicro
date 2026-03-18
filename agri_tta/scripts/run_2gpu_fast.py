"""
双卡快速训练 - 单进程交替使用GPU 0/1，跳过已有checkpoint
"""

import os
import sys
import time
import pandas as pd
import torch
from itertools import product

sys.path.insert(0, '/home/deploy/weatherxrx/LargeMicro4090/code')

from config import *
from data_loader import get_dataloaders
from models import create_model
from train import train_model
from evaluate import evaluate_model


def run_experiment(model_name, station, horizon, device):
    """单个实验 - 在指定device上运行"""
    task_id = "{}_{}_{}" .format(model_name, station, horizon)
    save_path = os.path.join(CHECKPOINT_DIR, task_id + '.pt')

    # 跳过已完成
    if os.path.exists(save_path):
        return None

    t0 = time.time()
    try:
        train_loader, test_loader = get_dataloaders(
            station=station, variables=VARIABLES,
            lookback=LOOKBACK, horizon=horizon, batch_size=BATCH_SIZE
        )

        model = create_model(model_name, input_dim=len(VARIABLES),
                             seq_len=LOOKBACK, pred_len=horizon)

        config = {
            'device': device,
            'lr': LEARNING_RATE,
            'epochs': EPOCHS,
            'patience': EARLY_STOP_PATIENCE,
            'save_path': save_path
        }

        train_model(model, train_loader, test_loader, config)

        model.load_state_dict(torch.load(config['save_path'], map_location=device, weights_only=True))
        model = model.to(device)
        metrics = evaluate_model(model, test_loader, device)

        elapsed = time.time() - t0
        del model
        torch.cuda.empty_cache()

        return {
            'task_id': task_id, 'model': model_name,
            'station': station, 'horizon': horizon,
            'status': 'SUCCESS', 'time': elapsed, **metrics
        }

    except Exception as e:
        elapsed = time.time() - t0
        torch.cuda.empty_cache()
        return {
            'task_id': task_id, 'model': model_name,
            'station': station, 'horizon': horizon,
            'status': 'FAILED: {}'.format(str(e)), 'time': elapsed
        }


def main():
    print("=" * 70)
    print("曲周田间小气候 - 时序Baseline (Fast + Resume)")
    print("=" * 70)
    sys.stdout.flush()

    # 初始化两块GPU
    devices = []
    for gpu_id in AVAILABLE_GPUS:
        d = torch.device("cuda:{}".format(gpu_id))
        torch.zeros(1, device=d)
        devices.append(d)
        print("GPU {} ready: {}".format(gpu_id, torch.cuda.get_device_name(gpu_id)))

    tasks = list(product(MODELS, STATIONS, HORIZONS))
    total = len(tasks)

    existing = [f.replace('.pt', '') for f in os.listdir(CHECKPOINT_DIR) if f.endswith('.pt')]
    remaining = total - len(existing)

    print("Total: {} | Done: {} | Remaining: {}".format(total, len(existing), remaining))
    print("Batch: {} | LR: {}".format(BATCH_SIZE, LEARNING_RATE))
    print("=" * 70)
    sys.stdout.flush()

    results = []
    skipped = 0
    start_time = time.time()

    for i, (model_name, station, horizon) in enumerate(tasks):
        device = devices[i % len(devices)]
        gpu_id = AVAILABLE_GPUS[i % len(devices)]
        task_id = "{}_{}_{}" .format(model_name, station, horizon)

        result = run_experiment(model_name, station, horizon, device)

        if result is None:
            skipped += 1
            continue

        results.append(result)
        done_now = len(results)
        elapsed_total = time.time() - start_time

        if result['status'] == 'SUCCESS':
            avg_time = elapsed_total / done_now
            eta = avg_time * (remaining - done_now) / 60
            print("[{}/{}] GPU{} {} | {:.1f}s | MSE={:.4f} R2={:.4f} | ETA {:.0f}min".format(
                done_now, remaining, gpu_id, task_id,
                result['time'], result['MSE'], result['R2'], max(0, eta)))
        else:
            print("[{}/{}] GPU{} {} | FAIL: {}".format(
                done_now, remaining, gpu_id, task_id, result['status']))
        sys.stdout.flush()

    total_time = time.time() - start_time

    # 保存结果
    if results:
        df = pd.DataFrame(results)
        df.to_csv(os.path.join(RESULT_DIR, 'baseline_results.csv'), index=False)

    print("\n" + "=" * 70)
    print("DONE! {} success, {} skipped, {:.1f} min".format(len(results), skipped, total_time / 60))
    print("=" * 70)

    success = [r for r in results if r['status'] == 'SUCCESS']
    if success:
        df = pd.DataFrame(success)
        print("\nResults (mean across stations):")
        summary = df.groupby(['model', 'horizon']).agg({
            'MSE': 'mean', 'MAE': 'mean', 'RMSE': 'mean', 'R2': 'mean'
        }).round(4)
        print(summary.to_string())
        summary.to_csv(os.path.join(RESULT_DIR, 'baseline_summary.csv'))

    print("\nSaved to: {}".format(RESULT_DIR))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
