"""
双卡多线程并行训练 - Thread 0 用 GPU 0, Thread 1 用 GPU 1
跳过已有checkpoint的实验（支持断点续跑）
"""

import os
import sys
import time
import threading
import pandas as pd
import torch
from itertools import product

sys.path.insert(0, '/home/deploy/weatherxrx/LargeMicro4090/code')

from config import *
from data_loader import get_dataloaders
from models import create_model
from train import train_model
from evaluate import evaluate_model

# 线程安全的打印
print_lock = threading.Lock()

def safe_print(*args, **kwargs):
    with print_lock:
        print(*args, **kwargs)
        sys.stdout.flush()


def run_experiment(model_name, station, horizon, device):
    """单个实验"""
    task_id = "{}_{}_{}" .format(model_name, station, horizon)
    save_path = os.path.join(CHECKPOINT_DIR, task_id + '.pt')

    # 跳过已完成的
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


def gpu_thread(gpu_id, tasks, results, thread_name):
    """GPU线程：处理分配给自己的任务列表"""
    device = torch.device("cuda:{}".format(gpu_id))
    torch.zeros(1, device=device)  # 预热
    safe_print("[{}] GPU {} ready".format(thread_name, gpu_id))

    done = 0
    skipped = 0
    for i, (model_name, station, horizon) in enumerate(tasks):
        task_id = "{}_{}_{}" .format(model_name, station, horizon)
        safe_print("[{}] ({}/{}) {} ...".format(thread_name, i+1, len(tasks), task_id), end=" ")

        result = run_experiment(model_name, station, horizon, device)

        if result is None:
            safe_print("SKIP (exists)")
            skipped += 1
        elif result['status'] == 'SUCCESS':
            safe_print("OK {:.1f}s MSE={:.4f} R2={:.4f}".format(
                result['time'], result['MSE'], result['R2']))
            results.append(result)
            done += 1
        else:
            safe_print("FAIL {:.1f}s".format(result['time']))
            results.append(result)
            done += 1

    safe_print("[{}] Finished: {} done, {} skipped".format(thread_name, done, skipped))


def main():
    safe_print("=" * 70)
    safe_print("曲周田间小气候 - Baseline (2-GPU Threading)")
    safe_print("=" * 70)

    all_tasks = list(product(MODELS, STATIONS, HORIZONS))

    # 已有checkpoint数
    existing = [f.replace('.pt', '') for f in os.listdir(CHECKPOINT_DIR) if f.endswith('.pt')]
    safe_print("Total tasks: {} | Already done: {} | Remaining: ~{}".format(
        len(all_tasks), len(existing), len(all_tasks) - len(existing)))
    safe_print("Batch size: {} | Models: {}".format(BATCH_SIZE, MODELS))
    safe_print("=" * 70)

    # 均分任务给两个GPU：偶数索引给GPU0，奇数给GPU1
    tasks_gpu0 = [t for i, t in enumerate(all_tasks) if i % 2 == 0]
    tasks_gpu1 = [t for i, t in enumerate(all_tasks) if i % 2 == 1]

    results = []
    t0 = time.time()

    t1 = threading.Thread(target=gpu_thread, args=(0, tasks_gpu0, results, "GPU0"))
    t2 = threading.Thread(target=gpu_thread, args=(1, tasks_gpu1, results, "GPU1"))

    t1.start()
    t2.start()
    t1.join()
    t2.join()

    total_time = time.time() - t0

    # 合并之前的结果（从已有checkpoint加载评估）
    # 保存本次结果
    if results:
        df = pd.DataFrame(results)
        df.to_csv(os.path.join(RESULT_DIR, 'baseline_results.csv'), index=False)

    safe_print("\n" + "=" * 70)
    safe_print("DONE!")
    safe_print("=" * 70)

    success = [r for r in results if r['status'] == 'SUCCESS']
    failed = [r for r in results if r['status'] != 'SUCCESS']
    safe_print("This run: {} success, {} failed, time: {:.1f} min".format(
        len(success), len(failed), total_time / 60))

    if failed:
        safe_print("\nFailed:")
        for r in failed:
            safe_print("  - {}: {}".format(r['task_id'], r['status']))

    # 汇总表
    if success:
        df = pd.DataFrame(success)
        safe_print("\n" + "=" * 70)
        safe_print("Results (mean across stations)")
        safe_print("=" * 70)
        summary = df.groupby(['model', 'horizon']).agg({
            'MSE': 'mean', 'MAE': 'mean', 'RMSE': 'mean', 'R2': 'mean'
        }).round(4)
        safe_print(summary.to_string())
        summary.to_csv(os.path.join(RESULT_DIR, 'baseline_summary.csv'))

    safe_print("\nResults: {}".format(RESULT_DIR))


if __name__ == "__main__":
    main()
