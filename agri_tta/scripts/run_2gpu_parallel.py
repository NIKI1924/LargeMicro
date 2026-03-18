"""
2x4090 并行训练脚本（GPU 0 和 GPU 1）
"""

import os
import sys
import time
import pandas as pd
import torch
import torch.multiprocessing as mp
from itertools import product
from queue import Empty

# 添加代码目录到路径
sys.path.insert(0, '/home/deploy/weatherxrx/LargeMicro4090/code')

from config import *
from data_loader import get_dataloaders
from models import create_model
from train import train_model
from evaluate import evaluate_model


def run_single_experiment(gpu_id, model_name, station, horizon):
    """单个实验"""
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    device = 'cuda:0'

    task_id = f"{model_name}_{station}_{horizon}"
    start_time = time.time()

    try:
        # 加载数据
        train_loader, test_loader = get_dataloaders(
            station=station,
            variables=VARIABLES,
            lookback=LOOKBACK,
            horizon=horizon,
            batch_size=BATCH_SIZE
        )

        # 创建模型
        model = create_model(model_name, input_dim=len(VARIABLES), seq_len=LOOKBACK, pred_len=horizon)

        # 训练配置
        config = {
            'device': device,
            'lr': LEARNING_RATE,
            'epochs': EPOCHS,
            'patience': EARLY_STOP_PATIENCE,
            'save_path': f"{CHECKPOINT_DIR}/{task_id}.pt"
        }

        # 训练
        train_model(model, train_loader, test_loader, config)

        # 加载最佳模型并评估
        model.load_state_dict(torch.load(config['save_path'], map_location=device))
        model = model.to(device)
        metrics = evaluate_model(model, test_loader, device)

        elapsed = time.time() - start_time

        # 清理显存
        del model
        torch.cuda.empty_cache()

        return {
            'task_id': task_id,
            'model': model_name,
            'station': station,
            'horizon': horizon,
            'status': 'SUCCESS',
            'time': elapsed,
            **metrics
        }

    except Exception as e:
        elapsed = time.time() - start_time
        torch.cuda.empty_cache()
        return {
            'task_id': task_id,
            'model': model_name,
            'station': station,
            'horizon': horizon,
            'status': f'FAILED: {str(e)}',
            'time': elapsed
        }


def gpu_worker(gpu_id, task_queue, result_list):
    """GPU工作进程"""
    while True:
        try:
            task = task_queue.get(timeout=1)
        except Empty:
            if task_queue.empty():
                break
            continue

        if task is None:
            break

        model_name, station, horizon = task
        print(f"[GPU {gpu_id}] 开始: {model_name}_{station}_{horizon}")

        result = run_single_experiment(gpu_id, model_name, station, horizon)
        result_list.append(result)

        status = "OK" if result['status'] == 'SUCCESS' else "FAIL"
        mse_str = f"MSE={result.get('MSE', 0):.4f}" if result['status'] == 'SUCCESS' else result['status']
        print(f"[GPU {gpu_id}] {status} {result['task_id']} | {result['time']:.1f}s | {mse_str}")


def main():
    print("="*70)
    print("曲周田间小气候 - 时序Baseline实验")
    print("="*70)
    print(f"可用GPU: {AVAILABLE_GPUS}")
    print(f"模型: {MODELS}")
    print(f"预测窗口: {HORIZONS}")
    print(f"站点数: {len(STATIONS)}")

    # 生成所有任务
    tasks = list(product(MODELS, STATIONS, HORIZONS))
    print(f"总任务数: {len(tasks)}")
    print("="*70)

    # 创建任务队列
    task_queue = mp.Queue()
    for task in tasks:
        task_queue.put(task)

    # 添加结束信号
    for _ in AVAILABLE_GPUS:
        task_queue.put(None)

    # 创建共享结果列表
    manager = mp.Manager()
    result_list = manager.list()

    # 启动工作进程
    processes = []
    start_time = time.time()

    for gpu_id in AVAILABLE_GPUS:
        p = mp.Process(target=gpu_worker, args=(gpu_id, task_queue, result_list))
        p.start()
        processes.append(p)

    # 等待完成
    for p in processes:
        p.join()

    total_time = time.time() - start_time

    # 保存结果
    results_df = pd.DataFrame(list(result_list))
    results_df.to_csv(f"{RESULT_DIR}/baseline_results.csv", index=False)

    # 打印汇总
    print("\n" + "="*70)
    print("实验完成！")
    print("="*70)

    success = results_df[results_df['status'] == 'SUCCESS']
    failed = results_df[results_df['status'] != 'SUCCESS']

    print(f"成功: {len(success)}/{len(tasks)}, 失败: {len(failed)}")
    print(f"总耗时: {total_time/60:.1f} 分钟")

    if len(failed) > 0:
        print("\n失败任务:")
        for _, row in failed.iterrows():
            print(f"  - {row['task_id']}: {row['status']}")

    # 生成汇总表
    if len(success) > 0:
        print("\n" + "="*70)
        print("Baseline Results (Mean across stations)")
        print("="*70)

        summary = success.groupby(['model', 'horizon']).agg({
            'MSE': 'mean',
            'MAE': 'mean',
            'RMSE': 'mean',
            'R2': 'mean'
        }).round(4)

        print(summary.to_string())
        summary.to_csv(f"{RESULT_DIR}/baseline_summary.csv")

    print(f"\n结果已保存到: {RESULT_DIR}/")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
