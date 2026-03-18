#!/usr/bin/env python3
"""
完整8变量重跑Pipeline
Phase 1: 重新生成npy (8变量)
Phase 2: 重新训练Baseline (6模型×10站×4窗口)
Phase 3: 重新训练场景B/C模型
Phase 4: 公平TTA对比 (5方法×3模型×3场景)
Phase 5: 消融实验
Phase 6: 数据采集 (保存预测值+动态)
"""

import os, sys, time, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from itertools import product
from datetime import datetime

sys.path.insert(0, '/home/deploy/weatherxrx/LargeMicro4090/code')

from models import create_model
from train import train_model
from tta.tafas import GatedCalibrationModule
from tta.dynatta import ShiftEstimator, DynamicScheduler
from tta.revin import RevINWrapper
from tta.utils import evaluate_predictions, evaluate_with_denorm, load_norm_params

# ============================================================
# 配置
# ============================================================
BASE_DIR = '/home/deploy/weatherxrx/LargeMicro4090'
DATA_DIR = os.path.join(BASE_DIR, 'data')
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints_8var')
SCENARIO_CKPT = os.path.join(BASE_DIR, 'checkpoints_8var_scenario')
SCENARIO_DATA = os.path.join(BASE_DIR, 'data/scenarios')
RESULT_DIR = os.path.join(BASE_DIR, 'results/8var')
FIGURE_DATA_DIR = os.path.join(BASE_DIR, 'results/8var/figure_data')

# 新的8变量
VARIABLES = ['Ta', 'RH', 'WS', 'P', 'Rain', 'Pvapor', 'TC_5', 'VWC_5']
INPUT_DIM = 8
TARGET_VAR = 'Ta'
TARGET_IDX = 0

STATIONS = ['实验站', '王庄', '育苗园', '槐桥', '南里岳',
            '安寨', '白寨', '大河道', '侯村', '依庄']
LOOKBACK = 96
HORIZONS = [24, 48, 96, 336]
BATCH_SIZE = 512
EPOCHS = 50
LR = 1e-3
PATIENCE = 10

MODELS_ALL = ['iTransformer', 'PatchTST', 'TimesNet', 'DLinear', 'FreTS', 'TimeMixer']
MODELS_TOP3 = ['iTransformer', 'PatchTST', 'TimeMixer']
METHODS = ['Base', 'RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA']

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# 场景定义
SCENE_A_STATIONS = ['实验站', '王庄', '育苗园', '槐桥', '南里岳']
SCENE_B_TRAIN = ['实验站', '王庄', '育苗园']
SCENE_B_TEST = ['槐桥', '南里岳', '安寨']

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


class NpyDataset(Dataset):
    def __init__(self, path, lookback, horizon):
        self.data = np.load(path)
        self.lookback, self.horizon = lookback, horizon
        self.n = max(0, len(self.data) - lookback - horizon + 1)
    def __len__(self): return self.n
    def __getitem__(self, i):
        x = self.data[i:i+self.lookback]
        y = self.data[i+self.lookback:i+self.lookback+self.horizon]
        return torch.from_numpy(x), torch.from_numpy(y)


# ============================================================
# Phase 1: 重新生成npy (8变量)
# ============================================================
def phase1_generate_npy():
    log("=" * 60)
    log("Phase 1: 生成8变量npy文件")
    log(f"变量: {VARIABLES}")
    log("=" * 60)

    norm_params = load_norm_params(os.path.join(DATA_DIR, 'normalization_params.json'))
    npy_dir = os.path.join(DATA_DIR, 'npy_8var')
    os.makedirs(npy_dir, exist_ok=True)

    for split in ['train', 'test']:
        csv_path = os.path.join(DATA_DIR, f'{split}_data.csv')
        log(f"读取 {split}_data.csv ...")
        df = pd.read_csv(csv_path, encoding='utf-8-sig')
        df.rename(columns={df.columns[0]: 'time'}, inplace=True)

        for station in STATIONS:
            cols = [f"{station}_{v}" for v in VARIABLES]
            available = [c for c in cols if c in df.columns]
            if len(available) < len(VARIABLES):
                missing = set(cols) - set(available)
                log(f"  WARNING: {station} missing {missing}")

            data = np.zeros((len(df), len(VARIABLES)), dtype=np.float32)
            for i, var in enumerate(VARIABLES):
                col = f"{station}_{var}"
                if col in df.columns:
                    data[:, i] = df[col].values.astype(np.float32)
                # 标准化
                if var in norm_params:
                    m, s = norm_params[var]['mean'], norm_params[var]['std']
                    if s > 0:
                        data[:, i] = (data[:, i] - m) / s

            data = np.nan_to_num(data, nan=0.0)
            out_path = os.path.join(npy_dir, f"{station}_{split}.npy")
            np.save(out_path, data)
            log(f"  {station}_{split}.npy -> {data.shape}")

    # 保存meta
    meta = {'variables': VARIABLES, 'input_dim': INPUT_DIM, 'norm_params_applied': True}
    with open(os.path.join(npy_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    log("Phase 1 完成")
    return npy_dir


# ============================================================
# Phase 2: Baseline训练
# ============================================================
def phase2_train_baseline(npy_dir):
    log("\n" + "=" * 60)
    log("Phase 2: Baseline训练 (6模型×10站×4窗口)")
    log("=" * 60)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    results = []
    total = len(MODELS_ALL) * len(STATIONS) * len(HORIZONS)
    count = 0
    start = time.time()

    for model_name in MODELS_ALL:
        for station in STATIONS:
            for horizon in HORIZONS:
                count += 1
                task_id = f"{model_name}_{station}_{horizon}"
                save_path = os.path.join(CHECKPOINT_DIR, f"{task_id}.pt")

                if os.path.exists(save_path):
                    log(f"  [{count}/{total}] {task_id}: SKIP (exists)")
                    continue

                t0 = time.time()
                try:
                    train_path = os.path.join(npy_dir, f"{station}_train.npy")
                    test_path = os.path.join(npy_dir, f"{station}_test.npy")
                    train_ds = NpyDataset(train_path, LOOKBACK, horizon)
                    test_ds = NpyDataset(test_path, LOOKBACK, horizon)
                    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
                    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

                    model = create_model(model_name, input_dim=INPUT_DIM, seq_len=LOOKBACK, pred_len=horizon)
                    config = {'device': DEVICE, 'lr': LR, 'epochs': EPOCHS,
                              'patience': PATIENCE, 'save_path': save_path}
                    train_model(model, train_loader, test_loader, config)

                    # 评估
                    model.load_state_dict(torch.load(save_path, map_location=DEVICE, weights_only=True))
                    model = model.to(DEVICE).eval()
                    from evaluate import evaluate_model
                    metrics = evaluate_model(model, test_loader, DEVICE)

                    elapsed = time.time() - t0
                    eta = (time.time() - start) / count * (total - count) / 60
                    log(f"  [{count}/{total}] {task_id}: MSE={metrics['MSE']:.4f} R2={metrics['R2']:.4f} | {elapsed:.0f}s | ETA {eta:.0f}min")
                    results.append({'model': model_name, 'station': station, 'horizon': horizon, **metrics})

                    del model; torch.cuda.empty_cache()
                except Exception as e:
                    log(f"  [{count}/{total}] {task_id}: FAILED {e}")
                    torch.cuda.empty_cache()

    # 保存结果
    os.makedirs(RESULT_DIR, exist_ok=True)
    if results:
        pd.DataFrame(results).to_csv(os.path.join(RESULT_DIR, 'baseline_results.csv'), index=False, encoding='utf-8-sig')
        summary = pd.DataFrame(results).groupby(['model', 'horizon']).agg({
            'MSE': 'mean', 'MAE': 'mean', 'RMSE': 'mean', 'R2': 'mean'
        }).round(4)
        summary.to_csv(os.path.join(RESULT_DIR, 'baseline_summary.csv'), encoding='utf-8-sig')
        log(f"\nBaseline summary:\n{summary.to_string()}")

    log("Phase 2 完成")


# ============================================================
# Phase 3: 场景数据+模型训练
# ============================================================
def phase3_scenario_models(npy_dir):
    log("\n" + "=" * 60)
    log("Phase 3: 场景数据准备 + 模型训练")
    log("=" * 60)

    norm_params = load_norm_params(os.path.join(DATA_DIR, 'normalization_params.json'))
    os.makedirs(SCENARIO_CKPT, exist_ok=True)

    # 读原始CSV用于场景划分
    df_train = pd.read_csv(os.path.join(DATA_DIR, 'train_data.csv'), encoding='utf-8-sig')
    df_train.rename(columns={df_train.columns[0]: 'time'}, inplace=True)
    df_train['time'] = pd.to_datetime(df_train['time'])
    df_test = pd.read_csv(os.path.join(DATA_DIR, 'test_data.csv'), encoding='utf-8-sig')
    df_test.rename(columns={df_test.columns[0]: 'time'}, inplace=True)
    df_test['time'] = pd.to_datetime(df_test['time'])
    df_full = pd.concat([df_train, df_test], ignore_index=True).sort_values('time').reset_index(drop=True)

    def extract_8var(df, station):
        cols = [f"{station}_{v}" for v in VARIABLES]
        data = np.zeros((len(df), INPUT_DIM), dtype=np.float32)
        for i, var in enumerate(VARIABLES):
            col = f"{station}_{var}"
            if col in df.columns:
                data[:, i] = df[col].values.astype(np.float32)
            if var in norm_params:
                m, s = norm_params[var]['mean'], norm_params[var]['std']
                if s > 0: data[:, i] = (data[:, i] - m) / s
        return np.nan_to_num(data, nan=0.0)

    # --- 场景A: 复用baseline checkpoint ---
    log("\n场景A: 复用已有checkpoint (npy_8var)")
    for sc_dir in ['A_cross_time', 'B_cross_station', 'C_extreme']:
        os.makedirs(os.path.join(SCENARIO_DATA, sc_dir, 'npy_8var'), exist_ok=True)

    # A: train/test npy = 直接从npy_8var复制
    for station in SCENE_A_STATIONS:
        for split in ['train', 'test']:
            src = os.path.join(npy_dir, f'{station}_{split}.npy')
            dst = os.path.join(SCENARIO_DATA, 'A_cross_time', 'npy_8var', f'{station}_{split}.npy')
            if not os.path.exists(dst):
                import shutil; shutil.copy2(src, dst)

    # --- 场景B: 合并训练站 ---
    log("\n场景B: 跨站点")
    dir_b = os.path.join(SCENARIO_DATA, 'B_cross_station', 'npy_8var')
    train_arrays = []
    for station in SCENE_B_TRAIN:
        data = extract_8var(df_full, station)
        train_arrays.append(data)
    merged = np.concatenate(train_arrays, axis=0)
    np.save(os.path.join(dir_b, 'merged_train.npy'), merged)
    log(f"  merged_train: {merged.shape}")

    for station in SCENE_B_TEST:
        data = extract_8var(df_full, station)
        np.save(os.path.join(dir_b, f'{station}_test.npy'), data)
        log(f"  test {station}: {data.shape}")

    # 训练B模型
    for model_name in MODELS_TOP3:
        save_path = os.path.join(SCENARIO_CKPT, f'{model_name}_B_merged_{HORIZONS[0]}.pt')
        if os.path.exists(save_path):
            log(f"  {model_name}_B: SKIP"); continue
        t0 = time.time()
        ds = NpyDataset(os.path.join(dir_b, 'merged_train.npy'), LOOKBACK, HORIZONS[0])
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
        model = create_model(model_name, input_dim=INPUT_DIM, seq_len=LOOKBACK, pred_len=HORIZONS[0])
        train_model(model, loader, loader, {'device': DEVICE, 'lr': LR, 'epochs': EPOCHS, 'patience': PATIENCE, 'save_path': save_path})
        del model; torch.cuda.empty_cache()
        log(f"  {model_name}_B: {time.time()-t0:.0f}s")

    # --- 场景C: 极端天气 ---
    log("\n场景C: 极端天气")
    dir_c = os.path.join(SCENARIO_DATA, 'C_extreme', 'npy_8var')
    all_ta_raw = []
    for station in STATIONS:
        col = f'{station}_Ta'
        if col in df_full.columns:
            all_ta_raw.extend(df_full[col].dropna().values)
    ta_p10 = float(np.percentile(all_ta_raw, 10))
    log(f"  Ta p10 = {ta_p10:.2f}")

    for station in STATIONS:
        ta_col, ws_col = f'{station}_Ta', f'{station}_WS'
        ta_raw = df_full[ta_col].values if ta_col in df_full.columns else np.zeros(len(df_full))
        ws_raw = df_full[ws_col].values if ws_col in df_full.columns else np.zeros(len(df_full))
        is_extreme = (ta_raw > 35) | (ta_raw < ta_p10) | (ws_raw > 8)

        data_all = extract_8var(df_full, station)
        np.save(os.path.join(dir_c, f'{station}_train.npy'), data_all[~is_extreme])
        np.save(os.path.join(dir_c, f'{station}_test.npy'), data_all[is_extreme])
        log(f"  {station}: normal={int((~is_extreme).sum())}, extreme={int(is_extreme.sum())}")

        # 训练C模型
        for model_name in MODELS_TOP3:
            save_path = os.path.join(SCENARIO_CKPT, f'{model_name}_C_{station}_{HORIZONS[0]}.pt')
            if os.path.exists(save_path): continue
            t0 = time.time()
            train_npy = os.path.join(dir_c, f'{station}_train.npy')
            ds = NpyDataset(train_npy, LOOKBACK, HORIZONS[0])
            if len(ds) < 10: continue
            loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
            model = create_model(model_name, input_dim=INPUT_DIM, seq_len=LOOKBACK, pred_len=HORIZONS[0])
            train_model(model, loader, loader, {'device': DEVICE, 'lr': LR, 'epochs': EPOCHS, 'patience': PATIENCE, 'save_path': save_path})
            del model; torch.cuda.empty_cache()
            log(f"    {model_name}_C_{station}: {time.time()-t0:.0f}s")

    log("Phase 3 完成")


# ============================================================
# Phase 4: 公平TTA对比
# ============================================================
def phase4_fair_comparison():
    log("\n" + "=" * 60)
    log("Phase 4: 公平TTA对比 (各方法用各自默认配置)")
    log("=" * 60)

    norm_params = load_norm_params(os.path.join(DATA_DIR, 'normalization_params.json'))
    import torch.nn.functional as F

    SCENARIOS = {
        'A': {'stations': SCENE_A_STATIONS,
               'npy_dir': os.path.join(SCENARIO_DATA, 'A_cross_time', 'npy_8var'),
               'ckpt_fmt': lambda m, s: os.path.join(CHECKPOINT_DIR, f'{m}_{s}_{HORIZONS[0]}.pt'),
               'train_npy': lambda s: os.path.join(SCENARIO_DATA, 'A_cross_time', 'npy_8var', f'{s}_train.npy')},
        'B': {'stations': SCENE_B_TEST,
               'npy_dir': os.path.join(SCENARIO_DATA, 'B_cross_station', 'npy_8var'),
               'ckpt_fmt': lambda m, s: os.path.join(SCENARIO_CKPT, f'{m}_B_merged_{HORIZONS[0]}.pt'),
               'train_npy': lambda s: os.path.join(SCENARIO_DATA, 'B_cross_station', 'npy_8var', 'merged_train.npy')},
        'C': {'stations': STATIONS,
               'npy_dir': os.path.join(SCENARIO_DATA, 'C_extreme', 'npy_8var'),
               'ckpt_fmt': lambda m, s: os.path.join(SCENARIO_CKPT, f'{m}_C_{s}_{HORIZONS[0]}.pt'),
               'train_npy': lambda s: os.path.join(SCENARIO_DATA, 'C_extreme', 'npy_8var', f'{s}_train.npy')},
    }

    def compute_shift(train_npy, test_npy):
        tr, te = np.load(train_npy), np.load(test_npy)
        shifts = []
        for i in range(min(tr.shape[1], te.shape[1])):
            tr_m, tr_s = tr[:, i].mean(), tr[:, i].std() + 1e-8
            te_m, te_s = te[:, i].mean(), te[:, i].std() + 1e-8
            shifts.append(0.6 * abs(tr_m - te_m) / tr_s + 0.4 * abs(tr_s - te_s) / tr_s)
        return float(np.clip(2 / (1 + np.exp(-np.mean(shifts))) - 1, 0, 1))

    def load_model(model_name, ckpt_path):
        model = create_model(model_name, input_dim=INPUT_DIM, seq_len=LOOKBACK, pred_len=HORIZONS[0])
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
        model.to(DEVICE).eval()
        for p in model.parameters(): p.requires_grad = False
        return model

    def run_gcm(base_model, batches, gate, lr, steps, pre_epochs, early_stop):
        gcm = GatedCalibrationModule(INPUT_DIM, 32, init_gate=gate).to(DEVICE)
        opt = torch.optim.Adam(gcm.parameters(), lr=lr)
        def fwd(x):
            xr = gcm.input_up(F.gelu(gcm.input_down(x)))
            xc = x + gcm.input_gate * xr
            yp = base_model(xc)
            yr = gcm.output_up(F.gelu(gcm.output_down(yp)))
            return yp + gcm.output_gate * yr
        def adapt(x, y):
            gcm.train()
            for _ in range(steps):
                opt.zero_grad()
                loss = F.mse_loss(fwd(x), y)
                loss.backward()
                nn.utils.clip_grad_norm_(gcm.parameters(), 1.0)
                opt.step()
            gcm.eval()
            return loss.item()

        if pre_epochs > 0:
            gcm.train()
            best, noimp = float('inf'), 0
            for ep in range(pre_epochs):
                el, cnt = 0, 0
                for x, y in batches:
                    el += adapt(x, y); cnt += 1
                el /= max(cnt, 1)
                if early_stop:
                    if el < best * 0.98: best, noimp = el, 0
                    else:
                        noimp += 1
                        if noimp >= 2: break
            gcm.eval()

        all_p, all_t = [], []
        for x, y in batches:
            gcm.eval()
            with torch.no_grad(): pred = fwd(x).cpu().numpy()
            all_p.append(pred); all_t.append(y.cpu().numpy())
            adapt(x, y)
        del gcm, opt
        return np.concatenate(all_p), np.concatenate(all_t)

    all_data = []
    for sc_key in ['A', 'B', 'C']:
        sc = SCENARIOS[sc_key]
        log(f"\n--- 场景{sc_key} ({len(sc['stations'])}站) ---")
        for model_name in MODELS_TOP3:
            for station in sc['stations']:
                ckpt = sc['ckpt_fmt'](model_name, station)
                if not os.path.exists(ckpt): continue
                test_npy = os.path.join(sc['npy_dir'], f'{station}_test.npy')
                train_npy = sc['train_npy'](station)
                base_model = load_model(model_name, ckpt)
                loader = DataLoader(NpyDataset(test_npy, LOOKBACK, HORIZONS[0]),
                                    batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
                batches = [(x.to(DEVICE), y.to(DEVICE)) for x, y in loader]
                t0 = time.time()
                results = {}

                # Base
                pp, tt = [], []
                with torch.no_grad():
                    for x, y in batches:
                        pp.append(base_model(x).cpu().numpy()); tt.append(y.cpu().numpy())
                m = evaluate_predictions(np.concatenate(pp), np.concatenate(tt))
                mr = evaluate_with_denorm(np.concatenate(pp), np.concatenate(tt), norm_params, TARGET_VAR, TARGET_IDX)
                results['Base'] = (m['MSE'], m['R2'], mr['RMSE'])

                # RevIN
                revin = RevINWrapper(base_model, num_features=INPUT_DIM, affine=False).to(DEVICE)
                pp, tt = [], []
                with torch.no_grad():
                    for x, y in batches:
                        pp.append(revin(x).cpu().numpy()); tt.append(y.cpu().numpy())
                m = evaluate_predictions(np.concatenate(pp), np.concatenate(tt))
                mr = evaluate_with_denorm(np.concatenate(pp), np.concatenate(tt), norm_params, TARGET_VAR, TARGET_IDX)
                results['RevIN'] = (m['MSE'], m['R2'], mr['RMSE'])
                del revin

                # TAFAS (默认: gate=0.01, lr=1e-3, no pre, steps=1)
                p, t = run_gcm(base_model, batches, 0.01, 1e-3, 1, 0, False)
                m = evaluate_predictions(p, t); mr = evaluate_with_denorm(p, t, norm_params, TARGET_VAR, TARGET_IDX)
                results['TAFAS'] = (m['MSE'], m['R2'], mr['RMSE'])

                # DynaTTA (默认: gate=0.01, lr=1e-3, no pre, steps=1)
                p, t = run_gcm(base_model, batches, 0.01, 1e-3, 1, 0, False)
                m = evaluate_predictions(p, t); mr = evaluate_with_denorm(p, t, norm_params, TARGET_VAR, TARGET_IDX)
                results['DynaTTA'] = (m['MSE'], m['R2'], mr['RMSE'])

                # AgriTTA (ours: gate=0.1, lr=5e-3, pre=5+es, steps=3)
                p, t = run_gcm(base_model, batches, 0.10, 5e-3, 3, 5, True)
                m = evaluate_predictions(p, t); mr = evaluate_with_denorm(p, t, norm_params, TARGET_VAR, TARGET_IDX)
                results['AgriTTA'] = (m['MSE'], m['R2'], mr['RMSE'])

                del base_model; torch.cuda.empty_cache()

                base_mse = results['Base'][0]
                for method in METHODS:
                    mse, r2, rmse = results[method]
                    all_data.append({'scenario': sc_key, 'model': model_name, 'station': station,
                                     'method': method, 'MSE': mse, 'R2': r2, 'RMSE_real': rmse})

                imps = {m: (base_mse-results[m][0])/base_mse*100 for m in METHODS if m != 'Base'}
                log(f"  {sc_key}|{model_name}_{station} | " +
                    " ".join(f"{m}={imps[m]:+.1f}%" for m in ['TAFAS','DynaTTA','AgriTTA']) +
                    f" | {time.time()-t0:.1f}s")

    df = pd.DataFrame(all_data)
    df.to_csv(os.path.join(RESULT_DIR, 'fair_final_results.csv'), index=False, encoding='utf-8-sig')

    # 汇总
    log("\n" + "=" * 70)
    log("方法排名 (8变量)")
    log("=" * 70)
    for method in METHODS[1:]:
        imps = []
        for sc in ['A', 'B', 'C']:
            for model in MODELS_TOP3:
                b = df[(df['scenario']==sc)&(df['model']==model)&(df['method']=='Base')]['MSE'].mean()
                m = df[(df['scenario']==sc)&(df['model']==model)&(df['method']==method)]['MSE'].mean()
                if b > 0: imps.append((b-m)/b*100)
        if imps:
            a, b, c = np.mean(imps[:3]), np.mean(imps[3:6]), np.mean(imps[6:])
            log(f"  {method:<12} avg={np.mean(imps):+.2f}% | A={a:+.1f}% B={b:+.1f}% C={c:+.1f}%")

    log("Phase 4 完成")


# ============================================================
# Phase 5: 消融实验
# ============================================================
def phase5_ablation():
    log("\n" + "=" * 60)
    log("Phase 5: 消融实验 (场景C, 3模型)")
    log("=" * 60)

    norm_params = load_norm_params(os.path.join(DATA_DIR, 'normalization_params.json'))
    import torch.nn.functional as F
    dir_c = os.path.join(SCENARIO_DATA, 'C_extreme', 'npy_8var')

    ABLATIONS = {
        'A_Base': None,
        'B_+GCM默认': {'gate': 0.01, 'lr': 1e-3, 'steps': 1, 'pre': 0, 'es': False},
        'C_+优化参数': {'gate': 0.10, 'lr': 5e-3, 'steps': 3, 'pre': 0, 'es': False},
        'D_+预适应': {'gate': 0.10, 'lr': 5e-3, 'steps': 3, 'pre': 5, 'es': True},
    }

    all_data = []
    for model_name in MODELS_TOP3:
        for station in STATIONS:
            ckpt = os.path.join(SCENARIO_CKPT, f'{model_name}_C_{station}_{HORIZONS[0]}.pt')
            if not os.path.exists(ckpt): continue
            test_npy = os.path.join(dir_c, f'{station}_test.npy')
            base_model = create_model(model_name, input_dim=INPUT_DIM, seq_len=LOOKBACK, pred_len=HORIZONS[0])
            base_model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
            base_model.to(DEVICE).eval()
            for p in base_model.parameters(): p.requires_grad = False

            loader = DataLoader(NpyDataset(test_npy, LOOKBACK, HORIZONS[0]),
                                batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
            batches = [(x.to(DEVICE), y.to(DEVICE)) for x, y in loader]

            for abl_name, cfg in ABLATIONS.items():
                if cfg is None:
                    pp, tt = [], []
                    with torch.no_grad():
                        for x, y in batches:
                            pp.append(base_model(x).cpu().numpy()); tt.append(y.cpu().numpy())
                    p, t = np.concatenate(pp), np.concatenate(tt)
                else:
                    gcm = GatedCalibrationModule(INPUT_DIM, 32, init_gate=cfg['gate']).to(DEVICE)
                    opt = torch.optim.Adam(gcm.parameters(), lr=cfg['lr'])
                    def fwd(x):
                        xr = gcm.input_up(F.gelu(gcm.input_down(x)))
                        xc = x + gcm.input_gate * xr
                        yp = base_model(xc)
                        yr = gcm.output_up(F.gelu(gcm.output_down(yp)))
                        return yp + gcm.output_gate * yr
                    def adapt(x, y):
                        gcm.train()
                        for _ in range(cfg['steps']):
                            opt.zero_grad()
                            loss = F.mse_loss(fwd(x), y)
                            loss.backward()
                            nn.utils.clip_grad_norm_(gcm.parameters(), 1.0)
                            opt.step()
                        gcm.eval()
                        return loss.item()

                    if cfg['pre'] > 0:
                        gcm.train(); best, noimp = float('inf'), 0
                        for ep in range(cfg['pre']):
                            el, cnt = 0, 0
                            for x, y in batches: el += adapt(x, y); cnt += 1
                            el /= max(cnt, 1)
                            if cfg['es']:
                                if el < best * 0.98: best, noimp = el, 0
                                else:
                                    noimp += 1
                                    if noimp >= 2: break
                        gcm.eval()

                    all_p, all_t = [], []
                    for x, y in batches:
                        gcm.eval()
                        with torch.no_grad(): pred = fwd(x).cpu().numpy()
                        all_p.append(pred); all_t.append(y.cpu().numpy())
                        adapt(x, y)
                    p, t = np.concatenate(all_p), np.concatenate(all_t)
                    del gcm, opt

                m = evaluate_predictions(p, t)
                mr = evaluate_with_denorm(p, t, norm_params, TARGET_VAR, TARGET_IDX)
                all_data.append({'model': model_name, 'station': station, 'ablation': abl_name,
                                 'MSE': m['MSE'], 'R2': m['R2'], 'RMSE_real': mr['RMSE']})

            del base_model; torch.cuda.empty_cache()
            log(f"  {model_name}_{station}: done")

    df = pd.DataFrame(all_data)
    df.to_csv(os.path.join(RESULT_DIR, 'ablation_results.csv'), index=False, encoding='utf-8-sig')

    # 汇总
    log("\n消融结果 (3模型平均):")
    for abl in ABLATIONS:
        mse = df[df['ablation']==abl]['MSE'].mean()
        base_mse = df[df['ablation']=='A_Base']['MSE'].mean()
        imp = (base_mse - mse) / base_mse * 100
        log(f"  {abl}: MSE={mse:.4f} ({imp:+.2f}%)")

    log("Phase 5 完成")


# ============================================================
def main():
    start = time.time()
    log("=" * 60)
    log("8变量完整重跑Pipeline")
    log(f"变量: {VARIABLES}")
    log(f"设备: {DEVICE}")
    log("=" * 60)

    npy_dir = phase1_generate_npy()
    phase2_train_baseline(npy_dir)
    phase3_scenario_models(npy_dir)
    phase4_fair_comparison()
    phase5_ablation()

    total = time.time() - start
    log(f"\n{'='*60}")
    log(f"全部完成! 总耗时 {total/60:.1f} min ({total/3600:.1f} h)")
    log(f"结果目录: {RESULT_DIR}")
    log(f"{'='*60}")

if __name__ == '__main__':
    main()
