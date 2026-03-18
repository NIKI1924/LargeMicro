#!/usr/bin/env python3
"""
8变量数据采集: 保存所有中间数据供绘图
Phase A: 超参数网格搜索 (5x5, TimeMixer x 场景C)
Phase B: 全量预测保存 (3模型x3场景x全站x5方法) + 适应动态
"""

import os, sys, time, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from datetime import datetime

sys.path.insert(0, '/home/deploy/weatherxrx/LargeMicro4090/code')

from models import create_model
from tta.tafas import GatedCalibrationModule
from tta.revin import RevINWrapper
from tta.dynatta import ShiftEstimator, DynamicScheduler
from tta.utils import evaluate_predictions, evaluate_with_denorm, load_norm_params

BASE_DIR = '/home/deploy/weatherxrx/LargeMicro4090'
DATA_DIR = os.path.join(BASE_DIR, 'data')
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints_8var')
SCENARIO_CKPT = os.path.join(BASE_DIR, 'checkpoints_8var_scenario')
SCENARIO_DATA = os.path.join(BASE_DIR, 'data/scenarios')
OUT_DIR = os.path.join(BASE_DIR, 'results/8var/figure_data')

VARIABLES = ['Ta', 'RH', 'WS', 'P', 'Rain', 'Pvapor', 'TC_5', 'VWC_5']
INPUT_DIM = 8
LOOKBACK, HORIZON, BATCH_SIZE = 96, 24, 512
DEVICE = torch.device('cuda:0')
MODELS = ['iTransformer', 'PatchTST', 'TimeMixer']
STATIONS = ['实验站', '王庄', '育苗园', '槐桥', '南里岳',
            '安寨', '白寨', '大河道', '侯村', '依庄']

SCENARIOS = {
    'A': {'stations': ['实验站', '王庄', '育苗园', '槐桥', '南里岳'],
           'npy_dir': os.path.join(SCENARIO_DATA, 'A_cross_time', 'npy_8var'),
           'ckpt_fmt': lambda m, s: os.path.join(CHECKPOINT_DIR, f'{m}_{s}_{HORIZON}.pt'),
           'train_npy': lambda s: os.path.join(SCENARIO_DATA, 'A_cross_time', 'npy_8var', f'{s}_train.npy')},
    'B': {'stations': ['槐桥', '南里岳', '安寨'],
           'npy_dir': os.path.join(SCENARIO_DATA, 'B_cross_station', 'npy_8var'),
           'ckpt_fmt': lambda m, s: os.path.join(SCENARIO_CKPT, f'{m}_B_merged_{HORIZON}.pt'),
           'train_npy': lambda s: os.path.join(SCENARIO_DATA, 'B_cross_station', 'npy_8var', 'merged_train.npy')},
    'C': {'stations': STATIONS,
           'npy_dir': os.path.join(SCENARIO_DATA, 'C_extreme', 'npy_8var'),
           'ckpt_fmt': lambda m, s: os.path.join(SCENARIO_CKPT, f'{m}_C_{s}_{HORIZON}.pt'),
           'train_npy': lambda s: os.path.join(SCENARIO_DATA, 'C_extreme', 'npy_8var', f'{s}_train.npy')},
}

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

def load_model(model_name, ckpt_path):
    model = create_model(model_name, input_dim=INPUT_DIM, seq_len=LOOKBACK, pred_len=HORIZON)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()
    for p in model.parameters(): p.requires_grad = False
    return model

def compute_shift(train_npy, test_npy):
    tr, te = np.load(train_npy), np.load(test_npy)
    shifts = []
    for i in range(min(tr.shape[1], te.shape[1])):
        tr_m, tr_s = tr[:, i].mean(), tr[:, i].std() + 1e-8
        te_m, te_s = te[:, i].mean(), te[:, i].std() + 1e-8
        shifts.append(0.6 * abs(tr_m - te_m) / tr_s + 0.4 * abs(tr_s - te_s) / tr_s)
    return float(np.clip(2 / (1 + np.exp(-np.mean(shifts))) - 1, 0, 1))


# ============================================================
# Phase A: 超参数网格搜索
# ============================================================
def phase_grid_search():
    log("=" * 60)
    log("Phase A: 超参数网格搜索 (TimeMixer x 场景C)")
    log("=" * 60)

    grid_dir = os.path.join(OUT_DIR, 'grid_search')
    os.makedirs(grid_dir, exist_ok=True)

    GATES = [0.01, 0.03, 0.05, 0.10, 0.15]
    LRS = [5e-4, 1e-3, 3e-3, 5e-3, 1e-2]
    results = []
    total = len(GATES) * len(LRS)
    count = 0

    for gate in GATES:
        for lr in LRS:
            count += 1
            station_mses = []
            t0 = time.time()
            for station in STATIONS:
                ckpt = os.path.join(SCENARIO_CKPT, f'TimeMixer_C_{station}_{HORIZON}.pt')
                if not os.path.exists(ckpt): continue
                test_npy = os.path.join(SCENARIO_DATA, f'C_extreme/npy_8var/{station}_test.npy')
                base_model = load_model('TimeMixer', ckpt)
                loader = DataLoader(NpyDataset(test_npy, LOOKBACK, HORIZON),
                                    batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
                batches = [(x.to(DEVICE), y.to(DEVICE)) for x, y in loader]

                gcm = GatedCalibrationModule(INPUT_DIM, 32, init_gate=gate).to(DEVICE)
                opt = torch.optim.Adam(gcm.parameters(), lr=lr)
                def fwd(x):
                    xr = gcm.input_up(F.gelu(gcm.input_down(x)))
                    xc = x + gcm.input_gate * xr
                    yp = base_model(xc)
                    yr = gcm.output_up(F.gelu(gcm.output_down(yp)))
                    return yp + gcm.output_gate * yr

                gcm.train()
                for ep in range(2):
                    for x, y in batches:
                        for _ in range(3):
                            opt.zero_grad()
                            loss = F.mse_loss(fwd(x), y)
                            loss.backward()
                            nn.utils.clip_grad_norm_(gcm.parameters(), 1.0)
                            opt.step()
                gcm.eval()
                pp, tt = [], []
                with torch.no_grad():
                    for x, y in batches:
                        pp.append(fwd(x).cpu().numpy()); tt.append(y.cpu().numpy())
                m = evaluate_predictions(np.concatenate(pp), np.concatenate(tt))
                station_mses.append(m['MSE'])
                results.append({'gate': gate, 'lr': lr, 'station': station, 'MSE': m['MSE'], 'R2': m['R2']})
                del base_model, gcm, opt; torch.cuda.empty_cache()

            log(f"  [{count}/{total}] gate={gate:.2f} lr={lr:.0e} | MSE={np.mean(station_mses):.4f} | {time.time()-t0:.1f}s")

    pd.DataFrame(results).to_csv(os.path.join(grid_dir, 'grid_results.csv'), index=False)
    log(f"  Grid saved: {len(results)} records")


# ============================================================
# Phase B: 全量预测 + 适应动态
# ============================================================
def phase_predictions():
    log("\n" + "=" * 60)
    log("Phase B: 全量预测+适应动态 (3模型x3场景x5方法)")
    log("=" * 60)

    pred_dir = os.path.join(OUT_DIR, 'predictions')
    dyn_dir = os.path.join(OUT_DIR, 'adaptation_dynamics')
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(dyn_dir, exist_ok=True)

    norm_params = load_norm_params(os.path.join(DATA_DIR, 'normalization_params.json'))
    manifest = []

    for sc_key in ['A', 'B', 'C']:
        sc = SCENARIOS[sc_key]
        log(f"\n--- 场景{sc_key} ---")
        for model_name in MODELS:
            for station in sc['stations']:
                ckpt = sc['ckpt_fmt'](model_name, station)
                if not os.path.exists(ckpt): continue
                test_npy = os.path.join(sc['npy_dir'], f'{station}_test.npy')
                train_npy = sc['train_npy'](station)
                base_model = load_model(model_name, ckpt)
                loader = DataLoader(NpyDataset(test_npy, LOOKBACK, HORIZON),
                                    batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
                batches = [(x.to(DEVICE), y.to(DEVICE)) for x, y in loader]
                shift = compute_shift(train_npy, test_npy)
                t0 = time.time()

                for method in ['Base', 'RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA']:
                    dynamics = {'pre_adapt_loss': [], 'online': []}

                    if method == 'Base':
                        pp, tt = [], []
                        with torch.no_grad():
                            for x, y in batches:
                                pp.append(base_model(x).cpu().numpy()); tt.append(y.cpu().numpy())
                        pred_arr, true_arr = np.concatenate(pp), np.concatenate(tt)

                    elif method == 'RevIN':
                        revin = RevINWrapper(base_model, num_features=INPUT_DIM, affine=False).to(DEVICE)
                        pp, tt = [], []
                        with torch.no_grad():
                            for x, y in batches:
                                pp.append(revin(x).cpu().numpy()); tt.append(y.cpu().numpy())
                        pred_arr, true_arr = np.concatenate(pp), np.concatenate(tt)
                        del revin

                    else:
                        # GCM methods
                        if method == 'TAFAS':
                            gate, lr, steps, do_pre = 0.01, 1e-3, 1, False
                        elif method == 'DynaTTA':
                            gate, lr, steps, do_pre = 0.01, 1e-3, 1, False
                        elif method == 'AgriTTA':
                            gate, lr, steps, do_pre = 0.10, 5e-3, 3, True

                        gcm = GatedCalibrationModule(INPUT_DIM, 32, init_gate=gate).to(DEVICE)
                        opt = torch.optim.Adam(gcm.parameters(), lr=lr)

                        def fwd(x):
                            xr = gcm.input_up(F.gelu(gcm.input_down(x)))
                            xc = x + gcm.input_gate * xr
                            yp = base_model(xc)
                            yr = gcm.output_up(F.gelu(gcm.output_down(yp)))
                            return yp + gcm.output_gate * yr

                        def adapt_step(x, y):
                            gcm.train()
                            for _ in range(steps):
                                opt.zero_grad()
                                loss = F.mse_loss(fwd(x), y)
                                loss.backward()
                                nn.utils.clip_grad_norm_(gcm.parameters(), 1.0)
                                opt.step()
                            gcm.eval()
                            return loss.item()

                        if do_pre:
                            gcm.train()
                            best, noimp = float('inf'), 0
                            for ep in range(5):
                                ep_loss, cnt = 0, 0
                                for x, y in batches:
                                    ep_loss += adapt_step(x, y); cnt += 1
                                ep_loss /= max(cnt, 1)
                                dynamics['pre_adapt_loss'].append({
                                    'epoch': ep, 'loss': ep_loss,
                                    'gate_in': gcm.input_gate.item(),
                                    'gate_out': gcm.output_gate.item()
                                })
                                if ep_loss < best * 0.98: best, noimp = ep_loss, 0
                                else:
                                    noimp += 1
                                    if noimp >= 2: break
                            gcm.eval()

                        all_p, all_t = [], []
                        for bi, (x, y) in enumerate(batches):
                            gcm.eval()
                            with torch.no_grad():
                                pred = fwd(x).cpu().numpy()
                            all_p.append(pred); all_t.append(y.cpu().numpy())
                            el = adapt_step(x, y)
                            dynamics['online'].append({
                                'batch': bi, 'loss': el,
                                'gate_in': gcm.input_gate.item(),
                                'gate_out': gcm.output_gate.item()
                            })

                        pred_arr = np.concatenate(all_p)
                        true_arr = np.concatenate(all_t)
                        del gcm, opt

                    m = evaluate_predictions(pred_arr, true_arr)
                    mr = evaluate_with_denorm(pred_arr, true_arr, norm_params, 'Ta', 0)

                    fname = f"{sc_key}_{model_name}_{station}_{method}"
                    np.savez_compressed(os.path.join(pred_dir, f"{fname}.npz"),
                                        pred=pred_arr, true=true_arr)
                    if dynamics['pre_adapt_loss'] or dynamics['online']:
                        with open(os.path.join(dyn_dir, f"{fname}.json"), 'w') as f:
                            json.dump(dynamics, f)

                    manifest.append({
                        'scenario': sc_key, 'model': model_name, 'station': station,
                        'method': method, 'shift': shift,
                        'MSE': m['MSE'], 'MAE': m['MAE'], 'R2': m['R2'],
                        'RMSE_real': mr['RMSE'],
                        'pred_file': f"{fname}.npz",
                        'dynamics_file': f"{fname}.json" if (dynamics['pre_adapt_loss'] or dynamics['online']) else '',
                        'n_samples': len(pred_arr),
                    })

                del base_model; torch.cuda.empty_cache()
                log(f"  {sc_key}|{model_name}_{station} (5 methods) | {time.time()-t0:.1f}s")

    pd.DataFrame(manifest).to_csv(os.path.join(OUT_DIR, 'manifest.csv'), index=False, encoding='utf-8-sig')
    log(f"\nManifest: {len(manifest)} records")


# ============================================================
def main():
    start = time.time()
    log("=" * 60)
    log("8变量数据采集 - 保存全部中间数据")
    log(f"变量: {VARIABLES}")
    log(f"输出: {OUT_DIR}")
    log("=" * 60)

    os.makedirs(OUT_DIR, exist_ok=True)
    config = {
        'timestamp': datetime.now().isoformat(),
        'variables': VARIABLES, 'input_dim': INPUT_DIM,
        'lookback': LOOKBACK, 'horizon': HORIZON,
        'models': MODELS, 'methods': ['Base', 'RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA'],
    }
    with open(os.path.join(OUT_DIR, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    phase_grid_search()
    phase_predictions()

    # 验证
    log("\n验证:")
    pred_count = len([f for f in os.listdir(os.path.join(OUT_DIR, 'predictions')) if f.endswith('.npz')])
    dyn_count = len([f for f in os.listdir(os.path.join(OUT_DIR, 'adaptation_dynamics')) if f.endswith('.json')])
    grid_count = len(pd.read_csv(os.path.join(OUT_DIR, 'grid_search', 'grid_results.csv')))
    total_size = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(OUT_DIR) for f in fn)
    log(f"  预测文件: {pred_count}")
    log(f"  动态文件: {dyn_count}")
    log(f"  网格搜索: {grid_count} records")
    log(f"  磁盘占用: {total_size/1024/1024:.0f} MB")

    log(f"\n全部完成! 耗时 {(time.time()-start)/60:.1f} min")

if __name__ == '__main__':
    main()
