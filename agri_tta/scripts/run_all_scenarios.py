#!/usr/bin/env python3
"""
三场景TTA对比实验 - 完整Pipeline
用法: nohup python run_all_scenarios.py > scenario_output.log 2>&1 &

Phase 1: 数据准备 - 生成三场景的npy文件
Phase 2: 模型训练 - 场景B/C需要重新训练
Phase 3: TTA评估 - 5种方法对比
Phase 4: 汇总分析 - 生成结果表格
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from datetime import datetime

sys.path.insert(0, '/home/deploy/weatherxrx/LargeMicro4090/code')

from config import (BASE_DIR, DATA_DIR, CHECKPOINT_DIR, RESULT_DIR,
                     STATIONS, VARIABLES, LOOKBACK, BATCH_SIZE,
                     EPOCHS, LEARNING_RATE, EARLY_STOP_PATIENCE)
from models import create_model
from train import train_model
from tta import RevINWrapper, TAFAS, DynaTTA, AgriTTABase
from tta.utils import (collect_predictions, collect_predictions_online,
                       evaluate_predictions, evaluate_with_denorm, load_norm_params)

# ============================================================
# 配置
# ============================================================
HORIZON = 24
MODELS = ['iTransformer', 'PatchTST', 'TimeMixer']
METHODS = ['None', 'RevIN', 'TAFAS', 'DynaTTA', 'AgriTTABase']
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

SCENARIO_DIR = os.path.join(DATA_DIR, 'scenarios')
SCENARIO_CKPT_DIR = os.path.join(BASE_DIR, 'checkpoints_scenario')
SCENARIO_RESULT_DIR = os.path.join(RESULT_DIR, 'scenarios')

# 场景定义
SCENE_A_STATIONS = ['实验站', '王庄', '育苗园', '槐桥', '南里岳']
SCENE_B_TRAIN_STATIONS = ['实验站', '王庄', '育苗园']
SCENE_B_TEST_STATIONS = ['槐桥', '南里岳', '安寨']


def log(msg):
    ts = datetime.now().strftime('%H:%M:%S')
    print(f"[{ts}] {msg}", flush=True)


# ============================================================
# Dataset (复用原始设计)
# ============================================================
class NpyDataset(Dataset):
    def __init__(self, npy_path, lookback, horizon):
        self.lookback = lookback
        self.horizon = horizon
        self.data = np.load(npy_path)
        self.n_samples = max(0, len(self.data) - lookback - horizon + 1)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.lookback]
        y = self.data[idx + self.lookback : idx + self.lookback + self.horizon]
        return torch.from_numpy(x), torch.from_numpy(y)


# ============================================================
# Phase 1: 数据准备
# ============================================================
def extract_station_data(df_full, station, norm_params):
    """从宽表提取单站数据并标准化"""
    cols = [f"{station}_{v}" for v in VARIABLES]
    available = [c for c in cols if c in df_full.columns]
    if not available:
        return None
    data = df_full[available].values.astype(np.float32)
    for i, var in enumerate(VARIABLES):
        if var in norm_params:
            m, s = norm_params[var]['mean'], norm_params[var]['std']
            if s > 0:
                data[:, i] = (data[:, i] - m) / s
    data = np.nan_to_num(data, nan=0.0)
    return data


def prepare_all_scenarios():
    log("=" * 60)
    log("Phase 1: 数据准备")
    log("=" * 60)

    norm_params = load_norm_params(os.path.join(DATA_DIR, 'normalization_params.json'))

    # 读取原始CSV
    log("读取 train_data.csv ...")
    df_train = pd.read_csv(os.path.join(DATA_DIR, 'train_data.csv'), encoding='utf-8-sig')
    df_train.rename(columns={df_train.columns[0]: 'time'}, inplace=True)
    df_train['time'] = pd.to_datetime(df_train['time'])
    log(f"  train: {len(df_train)} rows, {df_train['time'].min()} ~ {df_train['time'].max()}")

    log("读取 test_data.csv ...")
    df_test = pd.read_csv(os.path.join(DATA_DIR, 'test_data.csv'), encoding='utf-8-sig')
    df_test.rename(columns={df_test.columns[0]: 'time'}, inplace=True)
    df_test['time'] = pd.to_datetime(df_test['time'])
    log(f"  test: {len(df_test)} rows, {df_test['time'].min()} ~ {df_test['time'].max()}")

    df_full = pd.concat([df_train, df_test], ignore_index=True).sort_values('time').reset_index(drop=True)
    log(f"  combined: {len(df_full)} rows")

    scenario_info = {}

    # --- 场景A: 跨时段 ---
    log("\n--- 场景A: 跨时段 (Temporal Shift) ---")
    dir_a = os.path.join(SCENARIO_DIR, 'A_cross_time', 'npy')
    os.makedirs(dir_a, exist_ok=True)

    for station in SCENE_A_STATIONS:
        # train: 原始train时段
        data_tr = extract_station_data(df_train, station, norm_params)
        np.save(os.path.join(dir_a, f'{station}_train.npy'), data_tr)
        # test: 原始test时段
        data_te = extract_station_data(df_test, station, norm_params)
        np.save(os.path.join(dir_a, f'{station}_test.npy'), data_te)
        log(f"  {station}: train={data_tr.shape}, test={data_te.shape}")

    scenario_info['A'] = {
        'name': 'cross_time', 'shift': 'temporal',
        'train_stations': SCENE_A_STATIONS,
        'test_stations': SCENE_A_STATIONS,
        'description': '训练2021-05~2022-12, 测试2023-01~2023-08'
    }

    # --- 场景B: 跨站点 ---
    log("\n--- 场景B: 跨站点 (Spatial Shift) ---")
    dir_b = os.path.join(SCENARIO_DIR, 'B_cross_station', 'npy')
    os.makedirs(dir_b, exist_ok=True)

    # 训练集: 合并3个训练站点的全时段数据
    train_arrays = []
    for station in SCENE_B_TRAIN_STATIONS:
        data = extract_station_data(df_full, station, norm_params)
        train_arrays.append(data)
        log(f"  train station {station}: {data.shape}")

    merged_train = np.concatenate(train_arrays, axis=0)
    np.save(os.path.join(dir_b, 'merged_train.npy'), merged_train)
    log(f"  merged_train: {merged_train.shape}")

    # 测试集: 各测试站点单独
    for station in SCENE_B_TEST_STATIONS:
        data = extract_station_data(df_full, station, norm_params)
        np.save(os.path.join(dir_b, f'{station}_test.npy'), data)
        log(f"  test station {station}: {data.shape}")

    scenario_info['B'] = {
        'name': 'cross_station', 'shift': 'spatial',
        'train_stations': SCENE_B_TRAIN_STATIONS,
        'test_stations': SCENE_B_TEST_STATIONS,
        'merged_train_shape': list(merged_train.shape),
        'description': '训练[实验站,王庄,育苗园], 测试[槐桥,南里岳,安寨]'
    }

    # --- 场景C: 极端天气 ---
    log("\n--- 场景C: 极端天气 (Extreme Weather Shift) ---")
    dir_c = os.path.join(SCENARIO_DIR, 'C_extreme', 'npy')
    os.makedirs(dir_c, exist_ok=True)

    # 用原始温度计算10%分位数 (未标准化)
    all_ta_raw = []
    for station in STATIONS:
        col = f'{station}_Ta'
        if col in df_full.columns:
            vals = df_full[col].dropna().values
            all_ta_raw.extend(vals)
    ta_p10 = float(np.percentile(all_ta_raw, 10))
    log(f"  Ta 10th percentile = {ta_p10:.2f}°C")

    extreme_stats = {'ta_p10': ta_p10, 'high_temp_thresh': 35, 'high_wind_thresh': 8}
    c_test_stations = []

    for station in STATIONS:
        ta_col = f'{station}_Ta'
        ws_col = f'{station}_WS'
        if ta_col not in df_full.columns:
            continue

        ta_raw = df_full[ta_col].values
        ws_raw = df_full[ws_col].values if ws_col in df_full.columns else np.zeros(len(df_full))

        is_extreme = (ta_raw > 35) | (ta_raw < ta_p10) | (ws_raw > 8)
        is_normal = ~is_extreme

        data_all = extract_station_data(df_full, station, norm_params)

        data_normal = data_all[is_normal]
        data_extreme = data_all[is_extreme]

        if len(data_extreme) < LOOKBACK + HORIZON + 10:
            log(f"  {station}: 极端样本不足({len(data_extreme)}), 跳过")
            continue

        np.save(os.path.join(dir_c, f'{station}_train.npy'), data_normal)
        np.save(os.path.join(dir_c, f'{station}_test.npy'), data_extreme)
        c_test_stations.append(station)
        pct = len(data_extreme) / len(data_all) * 100
        log(f"  {station}: normal={len(data_normal)}, extreme={len(data_extreme)} ({pct:.1f}%)")

    scenario_info['C'] = {
        'name': 'extreme_weather', 'shift': 'distributional',
        'test_stations': c_test_stations,
        'thresholds': extreme_stats,
        'description': '训练常规天气, 测试极端天气(Ta>35|Ta<p10|WS>8)'
    }

    # 保存场景信息
    with open(os.path.join(SCENARIO_DIR, 'scenario_info.json'), 'w', encoding='utf-8') as f:
        json.dump(scenario_info, f, ensure_ascii=False, indent=2)
    log(f"\n场景信息已保存到 {SCENARIO_DIR}/scenario_info.json")

    return scenario_info


# ============================================================
# Phase 2: 模型训练
# ============================================================
def train_single(model_name, train_npy, horizon, save_path, device):
    """训练单个模型"""
    if os.path.exists(save_path):
        return 'SKIP'

    dataset = NpyDataset(train_npy, LOOKBACK, horizon)
    if len(dataset) < 10:
        return 'TOO_FEW'

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=0, pin_memory=True)

    model = create_model(model_name, input_dim=len(VARIABLES),
                         seq_len=LOOKBACK, pred_len=horizon)
    config = {
        'device': device, 'lr': LEARNING_RATE,
        'epochs': EPOCHS, 'patience': EARLY_STOP_PATIENCE,
        'save_path': save_path
    }
    train_model(model, loader, loader, config)
    del model
    torch.cuda.empty_cache()
    return 'OK'


def train_scenario_models(scenario_info):
    log("\n" + "=" * 60)
    log("Phase 2: 模型训练")
    log("=" * 60)
    os.makedirs(SCENARIO_CKPT_DIR, exist_ok=True)

    # 场景A: 复用已有checkpoint
    log("\n--- 场景A: 复用已有checkpoint ---")
    for model_name in MODELS:
        for station in SCENE_A_STATIONS:
            ckpt = os.path.join(CHECKPOINT_DIR, f'{model_name}_{station}_{HORIZON}.pt')
            exists = os.path.exists(ckpt)
            log(f"  {model_name}_{station}_{HORIZON}: {'OK' if exists else 'MISSING'}")

    # 场景B: 训练合并模型
    log("\n--- 场景B: 训练跨站点模型 ---")
    train_npy_b = os.path.join(SCENARIO_DIR, 'B_cross_station', 'npy', 'merged_train.npy')

    for model_name in MODELS:
        save_path = os.path.join(SCENARIO_CKPT_DIR, f'{model_name}_B_merged_{HORIZON}.pt')
        t0 = time.time()
        status = train_single(model_name, train_npy_b, HORIZON, save_path, DEVICE)
        elapsed = time.time() - t0
        log(f"  {model_name}_B_merged_{HORIZON}: {status} ({elapsed:.1f}s)")

    # 场景C: 训练normal-weather模型
    log("\n--- 场景C: 训练normal-weather模型 ---")
    c_stations = scenario_info['C']['test_stations']

    for model_name in MODELS:
        for station in c_stations:
            train_npy_c = os.path.join(SCENARIO_DIR, 'C_extreme', 'npy', f'{station}_train.npy')
            save_path = os.path.join(SCENARIO_CKPT_DIR, f'{model_name}_C_{station}_{HORIZON}.pt')
            t0 = time.time()
            status = train_single(model_name, train_npy_c, HORIZON, save_path, DEVICE)
            elapsed = time.time() - t0
            log(f"  {model_name}_C_{station}_{HORIZON}: {status} ({elapsed:.1f}s)")


# ============================================================
# Phase 3: TTA评估
# ============================================================
def build_tta_model(method, base_model, device):
    """构建TTA模型"""
    if method == 'None':
        return base_model, False
    elif method == 'RevIN':
        return RevINWrapper(base_model, num_features=len(VARIABLES),
                            affine=False, eps=1e-5).to(device), False
    elif method == 'TAFAS':
        return TAFAS(base_model, input_dim=len(VARIABLES),
                     hidden_dim=32, lr=1e-3).to(device), True
    elif method == 'DynaTTA':
        return DynaTTA(base_model, input_dim=len(VARIABLES),
                       hidden_dim=32, base_lr=1e-3).to(device), True
    elif method == 'AgriTTABase':
        return AgriTTABase(base_model, input_dim=len(VARIABLES),
                           hidden_dim=32, base_lr=1e-3).to(device), True
    else:
        raise ValueError(f"Unknown method: {method}")


def load_model(model_name, ckpt_path, horizon, device):
    """加载预训练模型"""
    model = create_model(model_name, input_dim=len(VARIABLES),
                         seq_len=LOOKBACK, pred_len=horizon)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model


def eval_one(model_name, ckpt_path, test_npy, method, norm_params, station_label):
    """评估单个实验"""
    base_model = load_model(model_name, ckpt_path, HORIZON, DEVICE)
    model, is_online = build_tta_model(method, base_model, DEVICE)

    dataset = NpyDataset(test_npy, LOOKBACK, HORIZON)
    if len(dataset) < 1:
        del model, base_model
        torch.cuda.empty_cache()
        return None

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=0, pin_memory=True)

    if is_online:
        preds, targets = collect_predictions_online(model, loader, DEVICE, adapt_every=1)
    else:
        preds, targets = collect_predictions(model, loader, DEVICE)

    m_norm = evaluate_predictions(preds, targets, target_var_idx=0)
    m_real = evaluate_with_denorm(preds, targets, norm_params,
                                  target_var='Ta', target_var_idx=0)

    result = {
        'model': model_name, 'station': station_label, 'method': method,
        'MSE_norm': m_norm['MSE'], 'MAE_norm': m_norm['MAE'],
        'R2_norm': m_norm['R2'], 'RMSE_real': m_real['RMSE'],
    }

    if hasattr(model, 'get_adapt_stats'):
        stats = model.get_adapt_stats()
        result['avg_shift'] = stats.get('avg_shift', 0)
        result['input_gate'] = stats.get('input_gate', 0)

    del model, base_model
    torch.cuda.empty_cache()
    return result


def run_scenario_eval(scenario_info):
    log("\n" + "=" * 60)
    log("Phase 3: TTA评估")
    log("=" * 60)

    norm_params = load_norm_params(os.path.join(DATA_DIR, 'normalization_params.json'))
    os.makedirs(SCENARIO_RESULT_DIR, exist_ok=True)
    all_results = []

    # --- 场景A ---
    log("\n--- 场景A: 跨时段 TTA评估 ---")
    npy_dir_a = os.path.join(SCENARIO_DIR, 'A_cross_time', 'npy')
    total_a = len(MODELS) * len(SCENE_A_STATIONS) * len(METHODS)
    count = 0

    for model_name in MODELS:
        for station in SCENE_A_STATIONS:
            ckpt = os.path.join(CHECKPOINT_DIR, f'{model_name}_{station}_{HORIZON}.pt')
            test_npy = os.path.join(npy_dir_a, f'{station}_test.npy')
            if not os.path.exists(ckpt):
                count += len(METHODS)
                continue
            for method in METHODS:
                count += 1
                t0 = time.time()
                r = eval_one(model_name, ckpt, test_npy, method, norm_params, station)
                if r:
                    r['scenario'] = 'A'
                    all_results.append(r)
                    log(f"  [{count}/{total_a}] A | {model_name}_{station} | {method:<12} | "
                        f"MSE={r['MSE_norm']:.4f} R2={r['R2_norm']:.4f} RMSE={r['RMSE_real']:.2f}C | "
                        f"{time.time()-t0:.1f}s")

    # --- 场景B ---
    log("\n--- 场景B: 跨站点 TTA评估 ---")
    npy_dir_b = os.path.join(SCENARIO_DIR, 'B_cross_station', 'npy')
    total_b = len(MODELS) * len(SCENE_B_TEST_STATIONS) * len(METHODS)
    count = 0

    for model_name in MODELS:
        ckpt = os.path.join(SCENARIO_CKPT_DIR, f'{model_name}_B_merged_{HORIZON}.pt')
        if not os.path.exists(ckpt):
            log(f"  SKIP {model_name}: checkpoint missing")
            count += len(SCENE_B_TEST_STATIONS) * len(METHODS)
            continue
        for station in SCENE_B_TEST_STATIONS:
            test_npy = os.path.join(npy_dir_b, f'{station}_test.npy')
            for method in METHODS:
                count += 1
                t0 = time.time()
                r = eval_one(model_name, ckpt, test_npy, method, norm_params, station)
                if r:
                    r['scenario'] = 'B'
                    all_results.append(r)
                    log(f"  [{count}/{total_b}] B | {model_name}_{station} | {method:<12} | "
                        f"MSE={r['MSE_norm']:.4f} R2={r['R2_norm']:.4f} RMSE={r['RMSE_real']:.2f}C | "
                        f"{time.time()-t0:.1f}s")

    # --- 场景C ---
    log("\n--- 场景C: 极端天气 TTA评估 ---")
    npy_dir_c = os.path.join(SCENARIO_DIR, 'C_extreme', 'npy')
    c_stations = scenario_info['C']['test_stations']
    total_c = len(MODELS) * len(c_stations) * len(METHODS)
    count = 0

    for model_name in MODELS:
        for station in c_stations:
            ckpt = os.path.join(SCENARIO_CKPT_DIR, f'{model_name}_C_{station}_{HORIZON}.pt')
            test_npy = os.path.join(npy_dir_c, f'{station}_test.npy')
            if not os.path.exists(ckpt):
                count += len(METHODS)
                continue
            for method in METHODS:
                count += 1
                t0 = time.time()
                r = eval_one(model_name, ckpt, test_npy, method, norm_params, station)
                if r:
                    r['scenario'] = 'C'
                    all_results.append(r)
                    log(f"  [{count}/{total_c}] C | {model_name}_{station} | {method:<12} | "
                        f"MSE={r['MSE_norm']:.4f} R2={r['R2_norm']:.4f} RMSE={r['RMSE_real']:.2f}C | "
                        f"{time.time()-t0:.1f}s")

    # 保存全部结果
    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(SCENARIO_RESULT_DIR, 'scenario_all_results.csv'),
              index=False, encoding='utf-8-sig')
    log(f"\n全部结果已保存: {len(all_results)} experiments")

    return df


# ============================================================
# Phase 4: 分析汇总
# ============================================================
def analyze_results(df):
    log("\n" + "=" * 60)
    log("Phase 4: 结果分析")
    log("=" * 60)

    METHOD_ORDER = ['None', 'RevIN', 'TAFAS', 'DynaTTA', 'AgriTTABase']
    SCENARIO_NAMES = {'A': '跨时段', 'B': '跨站点', 'C': '极端天气'}

    # 按场景×模型×方法 汇总
    summary = df.groupby(['scenario', 'model', 'method']).agg({
        'MSE_norm': 'mean', 'MAE_norm': 'mean',
        'R2_norm': 'mean', 'RMSE_real': 'mean',
    }).round(4)
    summary.to_csv(os.path.join(SCENARIO_RESULT_DIR, 'scenario_summary.csv'),
                   encoding='utf-8-sig')

    # 打印对比表
    log("\n" + "=" * 80)
    log("表: 三场景下各方法的预测性能对比 (MSE_norm / R2)")
    log("=" * 80)
    header = f"{'场景':<12} {'Model':<15}"
    for m in METHOD_ORDER:
        header += f" {'|':>1} {m:<14}"
    log(header)
    log("-" * len(header))

    for scenario in ['A', 'B', 'C']:
        sname = SCENARIO_NAMES.get(scenario, scenario)
        for model_name in MODELS:
            parts = [f"{sname:<12} {model_name:<15}"]
            for method in METHOD_ORDER:
                rows = df[(df['scenario'] == scenario) &
                          (df['model'] == model_name) &
                          (df['method'] == method)]
                if len(rows) > 0:
                    mse = rows['MSE_norm'].mean()
                    r2 = rows['R2_norm'].mean()
                    parts.append(f"{mse:.4f}/{r2:.4f}")
                else:
                    parts.append("   N/A       ")
            log(" | ".join(parts))
        log("")

    # 改进率表
    log("\n" + "=" * 80)
    log("表: TTA方法相对Baseline的改进率 (%MSE降低)")
    log("=" * 80)
    header2 = f"{'场景':<12} {'Model':<15}"
    for m in METHOD_ORDER[1:]:
        header2 += f" {'|':>1} {m:<14}"
    log(header2)
    log("-" * len(header2))

    improvement_rows = []
    for scenario in ['A', 'B', 'C']:
        sname = SCENARIO_NAMES.get(scenario, scenario)
        for model_name in MODELS:
            base_rows = df[(df['scenario'] == scenario) &
                           (df['model'] == model_name) &
                           (df['method'] == 'None')]
            if len(base_rows) == 0:
                continue
            base_mse = base_rows['MSE_norm'].mean()

            parts = [f"{sname:<12} {model_name:<15}"]
            for method in METHOD_ORDER[1:]:
                rows = df[(df['scenario'] == scenario) &
                          (df['model'] == model_name) &
                          (df['method'] == method)]
                if len(rows) > 0:
                    mse = rows['MSE_norm'].mean()
                    improv = (base_mse - mse) / base_mse * 100
                    parts.append(f"{improv:+.2f}%       ")
                    improvement_rows.append({
                        'scenario': scenario, 'model': model_name,
                        'method': method, 'improvement_pct': improv
                    })
                else:
                    parts.append("   N/A       ")
            log(" | ".join(parts))
        log("")

    # 保存改进率
    if improvement_rows:
        df_imp = pd.DataFrame(improvement_rows)
        df_imp.to_csv(os.path.join(SCENARIO_RESULT_DIR, 'improvement_rates.csv'),
                      index=False, encoding='utf-8-sig')

    # RMSE (°C) 表
    log("\n" + "=" * 80)
    log("表: RMSE_real (°C)")
    log("=" * 80)
    for scenario in ['A', 'B', 'C']:
        sname = SCENARIO_NAMES.get(scenario, scenario)
        for model_name in MODELS:
            parts = [f"{sname:<12} {model_name:<15}"]
            for method in METHOD_ORDER:
                rows = df[(df['scenario'] == scenario) &
                          (df['model'] == model_name) &
                          (df['method'] == method)]
                if len(rows) > 0:
                    rmse = rows['RMSE_real'].mean()
                    parts.append(f"{rmse:.2f}C        ")
                else:
                    parts.append("   N/A       ")
            log(" | ".join(parts))
        log("")

    # AgriTTABase vs Base 各场景汇总
    log("\n" + "=" * 80)
    log("AgriTTABase vs Base 改进率汇总 (模型平均)")
    log("=" * 80)
    for scenario in ['A', 'B', 'C']:
        sname = SCENARIO_NAMES.get(scenario, scenario)
        base_mse = df[(df['scenario'] == scenario) & (df['method'] == 'None')]['MSE_norm'].mean()
        agri_mse = df[(df['scenario'] == scenario) & (df['method'] == 'AgriTTABase')]['MSE_norm'].mean()
        if base_mse > 0:
            improv = (base_mse - agri_mse) / base_mse * 100
            log(f"  场景{scenario} ({sname:<6}): Base MSE={base_mse:.4f} -> AgriTTABase MSE={agri_mse:.4f} ({improv:+.2f}%)")

    log("\n分析完成!")


# ============================================================
# Main
# ============================================================
def main():
    start = time.time()
    log("=" * 60)
    log("三场景TTA对比实验 Pipeline")
    log(f"Models: {MODELS}")
    log(f"Methods: {METHODS}")
    log(f"Horizon: {HORIZON}")
    log(f"Device: {DEVICE}")
    log("=" * 60)

    # Phase 1
    scenario_info = prepare_all_scenarios()

    # Phase 2
    train_scenario_models(scenario_info)

    # Phase 3
    df = run_scenario_eval(scenario_info)

    # Phase 4
    if len(df) > 0:
        analyze_results(df)

    total = time.time() - start
    log(f"\n{'='*60}")
    log(f"全部完成! 总耗时: {total/60:.1f} min")
    log(f"结果目录: {SCENARIO_RESULT_DIR}")
    log(f"{'='*60}")


if __name__ == '__main__':
    main()
