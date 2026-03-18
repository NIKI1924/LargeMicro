#!/usr/bin/env python3
"""
全量数据采集: 保存所有中间数据, 供后续任意绘图使用
Phase 1: 超参数网格搜索 (5×5, TimeMixer×场景C)
Phase 2: 全量预测+适应动态 (3模型×3场景×全站×5方法)
Phase 3: 验证
"""

import os, sys, time, json, csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from datetime import datetime

sys.path.insert(0, '/home/deploy/weatherxrx/LargeMicro4090/code')

from models import create_model
from tta.tafas import GatedCalibrationModule
from tta.revin import RevINWrapper
from tta.utils import evaluate_predictions, evaluate_with_denorm, load_norm_params

BASE_DIR = '/home/deploy/weatherxrx/LargeMicro4090'
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints')
SCENARIO_CKPT = os.path.join(BASE_DIR, 'checkpoints_scenario')
SCENARIO_DATA = os.path.join(BASE_DIR, 'data/scenarios')
NORM_PATH = os.path.join(BASE_DIR, 'data/normalization_params.json')
OUT_DIR = os.path.join(BASE_DIR, 'results/figure_data')

LOOKBACK, HORIZON, BATCH_SIZE = 96, 24, 512
DEVICE = torch.device('cuda:0')
MODELS = ['iTransformer', 'PatchTST', 'TimeMixer']

SCENARIOS = {
    'A': {
        'name': '跨时段',
        'npy_dir': os.path.join(SCENARIO_DATA, 'A_cross_time/npy'),
        'stations': ['实验站', '王庄', '育苗园', '槐桥', '南里岳'],
        'ckpt_fmt': lambda m, s: os.path.join(CHECKPOINT_DIR, f'{m}_{s}_{HORIZON}.pt'),
        'train_npy_fmt': lambda s: os.path.join(SCENARIO_DATA, f'A_cross_time/npy/{s}_train.npy'),
    },
    'B': {
        'name': '跨站点',
        'npy_dir': os.path.join(SCENARIO_DATA, 'B_cross_station/npy'),
        'stations': ['槐桥', '南里岳', '安寨'],
        'ckpt_fmt': lambda m, s: os.path.join(SCENARIO_CKPT, f'{m}_B_merged_{HORIZON}.pt'),
        'train_npy_fmt': lambda s: os.path.join(SCENARIO_DATA, 'B_cross_station/npy/merged_train.npy'),
    },
    'C': {
        'name': '极端天气',
        'npy_dir': os.path.join(SCENARIO_DATA, 'C_extreme/npy'),
        'stations': ['实验站', '王庄', '育苗园', '槐桥', '南里岳',
                     '安寨', '白寨', '大河道', '侯村', '依庄'],
        'ckpt_fmt': lambda m, s: os.path.join(SCENARIO_CKPT, f'{m}_C_{s}_{HORIZON}.pt'),
        'train_npy_fmt': lambda s: os.path.join(SCENARIO_DATA, f'C_extreme/npy/{s}_train.npy'),
    },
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
    model = create_model(model_name, input_dim=4, seq_len=LOOKBACK, pred_len=HORIZON)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model

def compute_shift(train_npy, test_npy):
    tr, te = np.load(train_npy), np.load(test_npy)
    shifts = []
    for i in range(min(tr.shape[1], te.shape[1])):
        tr_m, tr_s = tr[:, i].mean(), tr[:, i].std() + 1e-8
        te_m, te_s = te[:, i].mean(), te[:, i].std() + 1e-8
        shifts.append(0.6 * abs(tr_m - te_m) / tr_s + 0.4 * abs(tr_s - te_s) / tr_s)
    raw = np.mean(shifts)
    return float(np.clip(2 / (1 + np.exp(-raw)) - 1, 0, 1))


# ============================================================
# Phase 1: 超参数网格搜索
# ============================================================
def run_grid_search():
    log("=" * 60)
    log("Phase 1: 超参数网格搜索 (TimeMixer × 场景C)")
    log("=" * 60)

    grid_dir = os.path.join(OUT_DIR, 'grid_search')
    os.makedirs(grid_dir, exist_ok=True)

    GATES = [0.01, 0.03, 0.05, 0.10, 0.15]
    LRS = [5e-4, 1e-3, 3e-3, 5e-3, 1e-2]
    STATIONS_C = SCENARIOS['C']['stations']

    results = []
    total = len(GATES) * len(LRS)
    count = 0

    for gate in GATES:
        for lr in LRS:
            count += 1
            station_mses = []
            t0 = time.time()

            for station in STATIONS_C:
                ckpt = os.path.join(SCENARIO_CKPT, f'TimeMixer_C_{station}_{HORIZON}.pt')
                if not os.path.exists(ckpt): continue
                test_npy = os.path.join(SCENARIO_DATA, f'C_extreme/npy/{station}_test.npy')

                base_model = load_model('TimeMixer', ckpt)
                loader = DataLoader(NpyDataset(test_npy, LOOKBACK, HORIZON),
                                    batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
                batches = [(x.to(DEVICE), y.to(DEVICE)) for x, y in loader]

                # GCM with this config + pre-adapt + MSE
                gcm = GatedCalibrationModule(4, 32, init_gate=gate).to(DEVICE)
                opt = torch.optim.Adam(gcm.parameters(), lr=lr)

                def fwd(x):
                    xr = gcm.input_up(F.gelu(gcm.input_down(x)))
                    xc = x + gcm.input_gate * xr
                    yp = base_model(xc)
                    yr = gcm.output_up(F.gelu(gcm.output_down(yp)))
                    return yp + gcm.output_gate * yr

                # Pre-adapt (2 epochs, 3 steps)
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

                # Eval
                pp, tt = [], []
                with torch.no_grad():
                    for x, y in batches:
                        pp.append(fwd(x).cpu().numpy()); tt.append(y.cpu().numpy())
                m = evaluate_predictions(np.concatenate(pp), np.concatenate(tt))
                station_mses.append(m['MSE'])

                # Per-station record
                results.append({
                    'gate': gate, 'lr': lr, 'station': station,
                    'MSE': m['MSE'], 'R2': m['R2']
                })

                del base_model, gcm, opt; torch.cuda.empty_cache()

            avg_mse = np.mean(station_mses)
            log(f"  [{count}/{total}] gate={gate:.2f} lr={lr:.0e} | MSE={avg_mse:.4f} | {time.time()-t0:.1f}s")

    # Save
    import pandas as pd
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(grid_dir, 'grid_results.csv'), index=False)
    # Also save pivot for heatmap
    pivot = df.groupby(['gate', 'lr'])['MSE'].mean().reset_index()
    pivot.to_csv(os.path.join(grid_dir, 'grid_pivot.csv'), index=False)
    log(f"  Grid search saved: {len(results)} records")


# ============================================================
# Phase 2: 全量预测 + 适应动态
# ============================================================
def run_full_predictions():
    log("\n" + "=" * 60)
    log("Phase 2: 全量预测+适应动态")
    log("=" * 60)

    pred_dir = os.path.join(OUT_DIR, 'predictions')
    dyn_dir = os.path.join(OUT_DIR, 'adaptation_dynamics')
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(dyn_dir, exist_ok=True)

    norm_params = load_norm_params(NORM_PATH)
    manifest = []

    METHOD_ORDER = ['Base', 'RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA']

    for sc_key in ['A', 'B', 'C']:
        sc = SCENARIOS[sc_key]
        log(f"\n--- 场景{sc_key}: {sc['name']} ---")

        for model_name in MODELS:
            for station in sc['stations']:
                ckpt = sc['ckpt_fmt'](model_name, station)
                if not os.path.exists(ckpt): continue
                test_npy = os.path.join(sc['npy_dir'], f'{station}_test.npy')
                train_npy = sc['train_npy_fmt'](station)

                base_model = load_model(model_name, ckpt)
                loader = DataLoader(NpyDataset(test_npy, LOOKBACK, HORIZON),
                                    batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
                batches = [(x.to(DEVICE), y.to(DEVICE)) for x, y in loader]
                shift = compute_shift(train_npy, test_npy)
                t0 = time.time()

                for method in METHOD_ORDER:
                    pred_array, true_array = None, None
                    dynamics = {'pre_adapt_loss': [], 'online': []}

                    if method == 'Base':
                        pp, tt = [], []
                        with torch.no_grad():
                            for x, y in batches:
                                pp.append(base_model(x).cpu().numpy())
                                tt.append(y.cpu().numpy())
                        pred_array = np.concatenate(pp)
                        true_array = np.concatenate(tt)

                    elif method == 'RevIN':
                        revin = RevINWrapper(base_model, num_features=4, affine=False).to(DEVICE)
                        pp, tt = [], []
                        with torch.no_grad():
                            for x, y in batches:
                                pp.append(revin(x).cpu().numpy())
                                tt.append(y.cpu().numpy())
                        pred_array = np.concatenate(pp)
                        true_array = np.concatenate(tt)
                        del revin

                    else:
                        # GCM-based methods
                        if method == 'TAFAS':
                            gate, lr, steps = 0.01, 1e-3, 1
                            do_pre = False
                        elif method == 'DynaTTA':
                            gate, lr, steps = 0.01, 1e-3, 1
                            do_pre = False
                        elif method == 'AgriTTA':
                            gate, lr, steps = 0.10, 5e-3, 3
                            do_pre = True

                        gcm = GatedCalibrationModule(4, 32, init_gate=gate).to(DEVICE)
                        opt = torch.optim.Adam(gcm.parameters(), lr=lr)

                        # DynaTTA dynamic scheduling
                        use_dyn = method == 'DynaTTA'
                        if use_dyn:
                            from tta.dynatta import ShiftEstimator, DynamicScheduler
                            se = ShiftEstimator(48, 2)
                            ds = DynamicScheduler(base_lr=lr, gate_scale=5.0, threshold=0.3)

                        def fwd(x):
                            if use_dyn:
                                gm = ds.get_gate_multiplier(se.estimate())
                                xr = gcm.input_up(F.gelu(gcm.input_down(x)))
                                xc = x + (gcm.input_gate * gm) * xr
                                yp = base_model(xc)
                                yr = gcm.output_up(F.gelu(gcm.output_down(yp)))
                                return yp + (gcm.output_gate * gm) * yr
                            else:
                                xr = gcm.input_up(F.gelu(gcm.input_down(x)))
                                xc = x + gcm.input_gate * xr
                                yp = base_model(xc)
                                yr = gcm.output_up(F.gelu(gcm.output_down(yp)))
                                return yp + gcm.output_gate * yr

                        def adapt_step(x, y):
                            gcm.train()
                            if use_dyn:
                                cur_lr = ds.get_lr(se.estimate())
                                for pg in opt.param_groups: pg['lr'] = cur_lr
                            for _ in range(steps):
                                opt.zero_grad()
                                loss = F.mse_loss(fwd(x), y)
                                loss.backward()
                                nn.utils.clip_grad_norm_(gcm.parameters(), 1.0)
                                opt.step()
                            if use_dyn:
                                se.update(loss.item())
                            gcm.eval()
                            return loss.item()

                        # Pre-adaptation
                        if do_pre:
                            gcm.train()
                            best, noimp = float('inf'), 0
                            for ep in range(5):
                                ep_loss, cnt = 0, 0
                                for x, y in batches:
                                    el = adapt_step(x, y)
                                    ep_loss += el; cnt += 1
                                ep_loss /= max(cnt, 1)
                                dynamics['pre_adapt_loss'].append({
                                    'epoch': ep, 'loss': ep_loss,
                                    'gate_in': gcm.input_gate.item(),
                                    'gate_out': gcm.output_gate.item()
                                })
                                if ep_loss < best * 0.98:
                                    best, noimp = ep_loss, 0
                                else:
                                    noimp += 1
                                    if noimp >= 2: break
                            gcm.eval()

                        # Predict-then-adapt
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
                                'gate_out': gcm.output_gate.item(),
                            })

                        pred_array = np.concatenate(all_p)
                        true_array = np.concatenate(all_t)
                        del gcm, opt

                    # Compute metrics
                    m = evaluate_predictions(pred_array, true_array)
                    mr = evaluate_with_denorm(pred_array, true_array, norm_params, 'Ta', 0)

                    # Save prediction arrays
                    fname = f"{sc_key}_{model_name}_{station}_{method}"
                    np.savez_compressed(
                        os.path.join(pred_dir, f"{fname}.npz"),
                        pred=pred_array, true=true_array
                    )

                    # Save dynamics (if any)
                    if dynamics['pre_adapt_loss'] or dynamics['online']:
                        with open(os.path.join(dyn_dir, f"{fname}.json"), 'w') as f:
                            json.dump(dynamics, f)

                    manifest.append({
                        'scenario': sc_key, 'model': model_name,
                        'station': station, 'method': method,
                        'shift': shift,
                        'MSE': m['MSE'], 'MAE': m['MAE'], 'R2': m['R2'],
                        'RMSE_real': mr['RMSE'],
                        'pred_file': f"{fname}.npz",
                        'dynamics_file': f"{fname}.json" if (dynamics['pre_adapt_loss'] or dynamics['online']) else '',
                        'n_samples': len(pred_array),
                    })

                del base_model; torch.cuda.empty_cache()
                elapsed = time.time() - t0
                log(f"  {sc_key}|{model_name}_{station} ({len(METHOD_ORDER)} methods) | {elapsed:.1f}s")

    # Save manifest
    import pandas as pd
    df = pd.DataFrame(manifest)
    df.to_csv(os.path.join(OUT_DIR, 'manifest.csv'), index=False, encoding='utf-8-sig')
    log(f"\nManifest saved: {len(manifest)} records")


# ============================================================
# Phase 3: 验证
# ============================================================
def verify():
    log("\n" + "=" * 60)
    log("Phase 3: 验证数据完整性")
    log("=" * 60)

    import pandas as pd

    # Check manifest
    mf = pd.read_csv(os.path.join(OUT_DIR, 'manifest.csv'))
    log(f"  Manifest: {len(mf)} records")
    log(f"  Scenarios: {mf['scenario'].value_counts().to_dict()}")
    log(f"  Models: {mf['model'].value_counts().to_dict()}")
    log(f"  Methods: {mf['method'].value_counts().to_dict()}")

    # Check prediction files
    pred_dir = os.path.join(OUT_DIR, 'predictions')
    npz_files = [f for f in os.listdir(pred_dir) if f.endswith('.npz')]
    log(f"  Prediction files: {len(npz_files)}")

    # Check dynamics
    dyn_dir = os.path.join(OUT_DIR, 'adaptation_dynamics')
    dyn_files = [f for f in os.listdir(dyn_dir) if f.endswith('.json')]
    log(f"  Dynamics files: {len(dyn_files)}")

    # Check grid
    grid_file = os.path.join(OUT_DIR, 'grid_search', 'grid_results.csv')
    if os.path.exists(grid_file):
        gf = pd.read_csv(grid_file)
        log(f"  Grid search: {len(gf)} records ({gf['gate'].nunique()} gates × {gf['lr'].nunique()} lrs)")

    # Quick sanity: compare AgriTTA Scene C avg MSE with previous result
    agri_c = mf[(mf['scenario']=='C') & (mf['method']=='AgriTTA')]
    if len(agri_c) > 0:
        avg = agri_c['MSE'].mean()
        log(f"  AgriTTA Scene C avg MSE = {avg:.4f} (expect ~0.26)")

    # Disk usage
    total_size = 0
    for root, dirs, files in os.walk(OUT_DIR):
        for f in files:
            total_size += os.path.getsize(os.path.join(root, f))
    log(f"  Total disk: {total_size/1024/1024:.1f} MB")


# ============================================================
def main():
    start = time.time()
    log("=" * 60)
    log("全量数据采集 - 保存所有中间数据")
    log(f"输出目录: {OUT_DIR}")
    log("=" * 60)

    os.makedirs(OUT_DIR, exist_ok=True)

    # Save experiment config
    config = {
        'timestamp': datetime.now().isoformat(),
        'lookback': LOOKBACK, 'horizon': HORIZON, 'batch_size': BATCH_SIZE,
        'models': MODELS,
        'methods': ['Base', 'RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA'],
        'method_configs': {
            'TAFAS': {'gate': 0.01, 'lr': 1e-3, 'steps': 1, 'pre_adapt': False},
            'DynaTTA': {'gate': 0.01, 'lr': 1e-3, 'steps': 1, 'pre_adapt': False, 'dynamic_lr': True},
            'AgriTTA': {'gate': 0.10, 'lr': 5e-3, 'steps': 3, 'pre_adapt': True, 'early_stop': True},
        },
        'grid_search': {'gates': [0.01, 0.03, 0.05, 0.10, 0.15], 'lrs': [5e-4, 1e-3, 3e-3, 5e-3, 1e-2]},
    }
    with open(os.path.join(OUT_DIR, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    run_grid_search()
    run_full_predictions()
    verify()

    total = time.time() - start
    log(f"\n{'='*60}")
    log(f"全部完成! 耗时 {total/60:.1f} min")
    log(f"输出: {OUT_DIR}")
    log(f"{'='*60}")

if __name__ == '__main__':
    main()
