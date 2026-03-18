#!/usr/bin/env python3
"""
三场景完整TTA实验 - 最优超参数版
nohup python -u scripts/run_full_optimized.py > results/full_optimized.log 2>&1 &

3模型 x 3场景 x 5方法 = 45组 (每组在多个站上取平均)
"""

import os, sys, time, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from datetime import datetime

sys.path.insert(0, '/home/deploy/weatherxrx/LargeMicro4090/code')

from models import create_model
from tta.tafas import GatedCalibrationModule
from tta.agri_tta import AgriTTALoss
from tta.dynatta import ShiftEstimator, DynamicScheduler
from tta.revin import RevINWrapper
from tta.utils import evaluate_predictions, evaluate_with_denorm, load_norm_params

# ============================================================
# 全局配置
# ============================================================
BASE_DIR = '/home/deploy/weatherxrx/LargeMicro4090'
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints')
SCENARIO_CKPT = os.path.join(BASE_DIR, 'checkpoints_scenario')
SCENARIO_DATA = os.path.join(BASE_DIR, 'data/scenarios')
RESULT_DIR = os.path.join(BASE_DIR, 'results/scenarios')
NORM_PATH = os.path.join(BASE_DIR, 'data/normalization_params.json')

VARIABLES = ['Ta', 'RH', 'WS', 'P']
LOOKBACK, HORIZON, BATCH_SIZE = 96, 24, 512
DEVICE = torch.device('cuda:0')

MODELS = ['iTransformer', 'PatchTST', 'TimeMixer']
METHODS = ['None', 'RevIN', 'TAFAS', 'DynaTTA', 'AgriTTABase']

# 最优超参数
BEST = {
    'init_gate': 0.1,
    'base_lr': 5e-3,
    'threshold': 0.1,
    'gate_scale': 10.0,
    'lr_scale': 2.0,
    'adapt_steps': 3,
    'pre_adapt_epochs': 2,
    'hidden_dim': 32,
    'grad_clip': 1.0,
    'lambda_huber': 1.0,
    'lambda_freq': 0.1,
    'lambda_physics': 0.05,
}

# 场景定义
SCENARIOS = {
    'A': {
        'name': '跨时段',
        'npy_dir': os.path.join(SCENARIO_DATA, 'A_cross_time/npy'),
        'stations': ['实验站', '王庄', '育苗园', '槐桥', '南里岳'],
        'ckpt_pattern': '{model}_{station}_{horizon}.pt',  # 用原始checkpoint
        'ckpt_dir': CHECKPOINT_DIR,
    },
    'B': {
        'name': '跨站点',
        'npy_dir': os.path.join(SCENARIO_DATA, 'B_cross_station/npy'),
        'stations': ['槐桥', '南里岳', '安寨'],
        'ckpt_pattern': '{model}_B_merged_{horizon}.pt',  # 用场景B checkpoint
        'ckpt_dir': SCENARIO_CKPT,
    },
    'C': {
        'name': '极端天气',
        'npy_dir': os.path.join(SCENARIO_DATA, 'C_extreme/npy'),
        'stations': ['实验站', '王庄', '育苗园', '槐桥', '南里岳',
                     '安寨', '白寨', '大河道', '侯村', '依庄'],
        'ckpt_pattern': '{model}_C_{station}_{horizon}.pt',
        'ckpt_dir': SCENARIO_CKPT,
    },
}

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================
# Dataset
# ============================================================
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
# 模型加载
# ============================================================
def load_base_model(model_name, ckpt_path):
    model = create_model(model_name, input_dim=4, seq_len=LOOKBACK, pred_len=HORIZON)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def get_ckpt_path(scenario_key, model_name, station):
    sc = SCENARIOS[scenario_key]
    pattern = sc['ckpt_pattern']
    fname = pattern.format(model=model_name, station=station, horizon=HORIZON)
    return os.path.join(sc['ckpt_dir'], fname)


def get_test_loader(scenario_key, station):
    npy_dir = SCENARIOS[scenario_key]['npy_dir']
    path = os.path.join(npy_dir, f'{station}_test.npy')
    ds = NpyDataset(path, LOOKBACK, HORIZON)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)


# ============================================================
# GCM-based TTA评估 (统一框架)
# ============================================================
class GCMAdapter:
    """统一的GCM适配框架, 适用于TAFAS/DynaTTA/AgriTTABase"""

    def __init__(self, base_model, method, params):
        self.base_model = base_model
        self.method = method
        self.p = params

        self.gcm = GatedCalibrationModule(4, params['hidden_dim'],
                                           params['init_gate']).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.gcm.parameters(), lr=params['base_lr'])

        # DynaTTA/AgriTTABase 用动态调度
        self.use_dynamic = method in ('DynaTTA', 'AgriTTABase')
        if self.use_dynamic:
            self.shift_est = ShiftEstimator(window_size=48, warmup_steps=2)
            self.dyn_sched = DynamicScheduler(
                base_lr=params['base_lr'], lr_scale=params['lr_scale'],
                gate_scale=params['gate_scale'], threshold=params['threshold']
            )

        # AgriTTABase 用多分量损失
        if method == 'AgriTTABase':
            self.criterion = AgriTTALoss(
                lambda_huber=params['lambda_huber'],
                lambda_freq=params['lambda_freq'],
                lambda_physics=params['lambda_physics']
            ).to(DEVICE)
        else:
            self.criterion = None

    def _get_gate_mult(self):
        if self.use_dynamic:
            shift = self.shift_est.estimate()
            return self.dyn_sched.get_gate_multiplier(shift)
        return 1.0

    def forward(self, x):
        gm = self._get_gate_mult()
        x_res = self.gcm.input_up(F.gelu(self.gcm.input_down(x)))
        x_cal = x + (self.gcm.input_gate * gm) * x_res
        y_pred = self.base_model(x_cal)
        y_res = self.gcm.output_up(F.gelu(self.gcm.output_down(y_pred)))
        return y_pred + (self.gcm.output_gate * gm) * y_res

    def adapt(self, x, y, n_steps):
        self.gcm.train()
        if self.use_dynamic:
            lr = self.dyn_sched.get_lr(self.shift_est.estimate())
            for pg in self.optimizer.param_groups:
                pg['lr'] = lr

        for _ in range(n_steps):
            self.optimizer.zero_grad()
            pred = self.forward(x)
            if self.criterion:
                loss, _ = self.criterion(pred, y)
            else:
                loss = F.mse_loss(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(self.gcm.parameters(), self.p['grad_clip'])
            self.optimizer.step()

        if self.use_dynamic:
            self.shift_est.update(loss.item())
        self.gcm.eval()


def eval_gcm_method(base_model, method, batches, params):
    """评估GCM系列方法 (TAFAS/DynaTTA/AgriTTABase)"""
    adapter = GCMAdapter(base_model, method, params)
    steps = params['adapt_steps']
    pre_epochs = params['pre_adapt_epochs']

    # Pre-adaptation
    if pre_epochs > 0:
        adapter.gcm.train()
        for _ in range(pre_epochs):
            for x, y in batches:
                adapter.adapt(x, y, steps)
        adapter.gcm.eval()

    # Predict-then-adapt
    all_preds, all_targets = [], []
    for x, y in batches:
        adapter.gcm.eval()
        with torch.no_grad():
            pred = adapter.forward(x).cpu().numpy()
        all_preds.append(pred)
        all_targets.append(y.cpu().numpy())
        adapter.adapt(x, y, steps)

    return np.concatenate(all_preds), np.concatenate(all_targets)


# ============================================================
# 单个实验
# ============================================================
def run_one(scenario_key, model_name, station, method, norm_params):
    """运行单个实验, 返回metrics dict"""
    ckpt = get_ckpt_path(scenario_key, model_name, station)
    if not os.path.exists(ckpt):
        return None

    loader = get_test_loader(scenario_key, station)
    batches = [(x.to(DEVICE), y.to(DEVICE)) for x, y in loader]
    if not batches:
        return None

    t0 = time.time()

    if method == 'None':
        base = load_base_model(model_name, ckpt)
        preds, targets = [], []
        with torch.no_grad():
            for x, y in batches:
                preds.append(base(x).cpu().numpy())
                targets.append(y.cpu().numpy())
        p, t = np.concatenate(preds), np.concatenate(targets)
        del base

    elif method == 'RevIN':
        base = load_base_model(model_name, ckpt)
        model = RevINWrapper(base, num_features=4, affine=False).to(DEVICE)
        preds, targets = [], []
        with torch.no_grad():
            for x, y in batches:
                preds.append(model(x).cpu().numpy())
                targets.append(y.cpu().numpy())
        p, t = np.concatenate(preds), np.concatenate(targets)
        del model, base

    else:  # TAFAS / DynaTTA / AgriTTABase
        base = load_base_model(model_name, ckpt)
        p, t = eval_gcm_method(base, method, batches, BEST)
        del base

    torch.cuda.empty_cache()

    m_norm = evaluate_predictions(p, t, target_var_idx=0)
    m_real = evaluate_with_denorm(p, t, norm_params, target_var='Ta', target_var_idx=0)

    return {
        'scenario': scenario_key, 'model': model_name,
        'station': station, 'method': method,
        'MSE': m_norm['MSE'], 'MAE': m_norm['MAE'],
        'R2': m_norm['R2'], 'RMSE_real': m_real['RMSE'],
        'time': time.time() - t0
    }


# ============================================================
# Main
# ============================================================
def main():
    start = time.time()
    log("=" * 70)
    log("三场景完整TTA实验 (最优超参数)")
    log(f"Models: {MODELS}")
    log(f"Methods: {METHODS}")
    log(f"Params: gate={BEST['init_gate']}, lr={BEST['base_lr']}, "
        f"thresh={BEST['threshold']}, gate_scale={BEST['gate_scale']}, "
        f"pre_epochs={BEST['pre_adapt_epochs']}, adapt_steps={BEST['adapt_steps']}")
    log("=" * 70)

    norm_params = load_norm_params(NORM_PATH)
    os.makedirs(RESULT_DIR, exist_ok=True)

    all_results = []
    total_exps = sum(len(MODELS) * len(sc['stations']) * len(METHODS)
                     for sc in SCENARIOS.values())
    count = 0

    for sc_key in ['A', 'B', 'C']:
        sc = SCENARIOS[sc_key]
        log(f"\n{'='*60}")
        log(f"场景{sc_key}: {sc['name']} ({len(sc['stations'])}站)")
        log(f"{'='*60}")

        for model_name in MODELS:
            for station in sc['stations']:
                for method in METHODS:
                    count += 1
                    r = run_one(sc_key, model_name, station, method, norm_params)
                    if r:
                        all_results.append(r)
                        log(f"  [{count}/{total_exps}] {sc_key} | {model_name}_{station} | "
                            f"{method:<12} | MSE={r['MSE']:.4f} R2={r['R2']:.4f} "
                            f"RMSE={r['RMSE_real']:.2f}C | {r['time']:.1f}s")
                    else:
                        log(f"  [{count}/{total_exps}] {sc_key} | {model_name}_{station} | "
                            f"{method:<12} | SKIP")

    # 保存原始结果
    import pandas as pd
    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(RESULT_DIR, 'optimized_all_results.csv'),
              index=False, encoding='utf-8-sig')

    # ============================================================
    # 汇总分析
    # ============================================================
    log("\n" + "=" * 80)
    log("表1: 三场景MSE对比 (站均值)")
    log("=" * 80)

    METHOD_ORDER = ['None', 'RevIN', 'TAFAS', 'DynaTTA', 'AgriTTABase']
    SC_NAMES = {'A': '跨时段', 'B': '跨站点', 'C': '极端天气'}

    # Header
    hdr = f"{'场景':<10} {'Model':<15}"
    for m in METHOD_ORDER:
        hdr += f" | {m:<14}"
    log(hdr)
    log("-" * len(hdr))

    summary_rows = []
    for sc_key in ['A', 'B', 'C']:
        for model_name in MODELS:
            parts = [f"{SC_NAMES[sc_key]:<10} {model_name:<15}"]
            for method in METHOD_ORDER:
                rows = [r for r in all_results
                        if r['scenario'] == sc_key and r['model'] == model_name and r['method'] == method]
                if rows:
                    mse = np.mean([r['MSE'] for r in rows])
                    r2 = np.mean([r['R2'] for r in rows])
                    parts.append(f"{mse:.4f}/{r2:.4f}")
                    summary_rows.append({
                        'scenario': sc_key, 'model': model_name,
                        'method': method, 'MSE': mse, 'R2': r2,
                        'RMSE_real': np.mean([r['RMSE_real'] for r in rows])
                    })
                else:
                    parts.append("     N/A      ")
            log(" | ".join(parts))
        log("")

    # 表2: 改进率
    log("=" * 80)
    log("表2: vs Base 改进率 (%MSE降低)")
    log("=" * 80)
    hdr2 = f"{'场景':<10} {'Model':<15}"
    for m in METHOD_ORDER[1:]:
        hdr2 += f" | {m:<14}"
    log(hdr2)
    log("-" * len(hdr2))

    improv_data = []
    for sc_key in ['A', 'B', 'C']:
        for model_name in MODELS:
            base_mse = None
            method_mses = {}
            for sr in summary_rows:
                if sr['scenario'] == sc_key and sr['model'] == model_name:
                    method_mses[sr['method']] = sr['MSE']
                    if sr['method'] == 'None':
                        base_mse = sr['MSE']

            if base_mse is None or base_mse == 0:
                continue

            parts = [f"{SC_NAMES[sc_key]:<10} {model_name:<15}"]
            for method in METHOD_ORDER[1:]:
                if method in method_mses:
                    imp = (base_mse - method_mses[method]) / base_mse * 100
                    parts.append(f"{imp:+.2f}%        ")
                    improv_data.append({
                        'scenario': sc_key, 'model': model_name,
                        'method': method, 'improvement': imp
                    })
                else:
                    parts.append("     N/A      ")
            log(" | ".join(parts))
        log("")

    # 表3: RMSE (°C)
    log("=" * 80)
    log("表3: RMSE_real (°C)")
    log("=" * 80)
    for sc_key in ['A', 'B', 'C']:
        for model_name in MODELS:
            parts = [f"{SC_NAMES[sc_key]:<10} {model_name:<15}"]
            for method in METHOD_ORDER:
                sr = [s for s in summary_rows
                      if s['scenario'] == sc_key and s['model'] == model_name and s['method'] == method]
                if sr:
                    parts.append(f"{sr[0]['RMSE_real']:.2f}C         ")
                else:
                    parts.append("     N/A      ")
            log(" | ".join(parts))
        log("")

    # 表4: 方法排名
    log("=" * 80)
    log("表4: 方法排名 (平均改进率)")
    log("=" * 80)

    if improv_data:
        df_imp = pd.DataFrame(improv_data)

        # 全局平均
        avg_imp = df_imp.groupby('method')['improvement'].mean().sort_values(ascending=False)
        log(f"{'排名':<5} {'方法':<15} {'平均改进率':>12} {'最佳场景':>10}")
        log("-" * 50)
        for rank, (method, imp) in enumerate(avg_imp.items(), 1):
            # 找最佳场景
            best_sc = df_imp[df_imp['method'] == method].groupby('scenario')['improvement'].mean()
            best_sc_key = best_sc.idxmax()
            best_val = best_sc.max()
            log(f"{rank:<5} {method:<15} {imp:>+11.2f}% {SC_NAMES.get(best_sc_key, best_sc_key):>10}({best_val:+.1f}%)")

        # 保存
        df_imp.to_csv(os.path.join(RESULT_DIR, 'optimized_improvement.csv'),
                      index=False, encoding='utf-8-sig')

    # AgriTTABase 汇总
    log("\n" + "=" * 80)
    log("AgriTTABase vs Base 改进率")
    log("=" * 80)
    for sc_key in ['A', 'B', 'C']:
        base_mses = [r['MSE'] for r in all_results
                     if r['scenario'] == sc_key and r['method'] == 'None']
        agri_mses = [r['MSE'] for r in all_results
                     if r['scenario'] == sc_key and r['method'] == 'AgriTTABase']
        if base_mses and agri_mses:
            bm, am = np.mean(base_mses), np.mean(agri_mses)
            imp = (bm - am) / bm * 100
            log(f"  场景{sc_key} ({SC_NAMES[sc_key]:<6}): "
                f"Base={bm:.4f} -> AgriTTABase={am:.4f} ({imp:+.2f}%)")

    total_time = time.time() - start
    log(f"\n{'='*70}")
    log(f"全部完成! 耗时 {total_time/60:.1f} min")
    log(f"结果: {RESULT_DIR}/optimized_all_results.csv")
    log(f"{'='*70}")


if __name__ == '__main__':
    main()
