#!/usr/bin/env python3
"""
补跑: progressive策略 x iTransformer/PatchTST x 3场景
加上Base/RevIN/TAFAS/DynaTTA对照, 组成完整最终结果表
"""

import os, sys, time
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

BASE_DIR = '/home/deploy/weatherxrx/LargeMicro4090'
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints')
SCENARIO_CKPT = os.path.join(BASE_DIR, 'checkpoints_scenario')
SCENARIO_DATA = os.path.join(BASE_DIR, 'data/scenarios')
NORM_PATH = os.path.join(BASE_DIR, 'data/normalization_params.json')
RESULT_DIR = os.path.join(BASE_DIR, 'results/scenarios')

LOOKBACK, HORIZON, BATCH_SIZE = 96, 24, 512
DEVICE = torch.device('cuda:0')

MODELS = ['iTransformer', 'PatchTST', 'TimeMixer']

# progressive参数 (与实验⑥完全一致)
AGGRESSIVE_PARAMS = {
    'init_gate': 0.1, 'base_lr': 5e-3, 'threshold': 0.1,
    'gate_scale': 10.0, 'hidden_dim': 32, 'grad_clip': 1.0, 'lr_scale': 2.0,
}

SCENARIOS = {
    'A': {
        'name': '跨时段',
        'npy_dir': os.path.join(SCENARIO_DATA, 'A_cross_time/npy'),
        'stations': ['实验站', '王庄', '育苗园', '槐桥', '南里岳'],
        'ckpt_fmt': lambda m, s: os.path.join(CHECKPOINT_DIR, f'{m}_{s}_{HORIZON}.pt'),
    },
    'B': {
        'name': '跨站点',
        'npy_dir': os.path.join(SCENARIO_DATA, 'B_cross_station/npy'),
        'stations': ['槐桥', '南里岳', '安寨'],
        'ckpt_fmt': lambda m, s: os.path.join(SCENARIO_CKPT, f'{m}_B_merged_{HORIZON}.pt'),
    },
    'C': {
        'name': '极端天气',
        'npy_dir': os.path.join(SCENARIO_DATA, 'C_extreme/npy'),
        'stations': ['实验站', '王庄', '育苗园', '槐桥', '南里岳',
                     '安寨', '白寨', '大河道', '侯村', '依庄'],
        'ckpt_fmt': lambda m, s: os.path.join(SCENARIO_CKPT, f'{m}_C_{s}_{HORIZON}.pt'),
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


class GCMAdapter:
    def __init__(self, base_model, params, use_dynamic=True, use_agri_loss=True):
        self.base_model = base_model
        self.gcm = GatedCalibrationModule(4, params['hidden_dim'], params['init_gate']).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.gcm.parameters(), lr=params['base_lr'])
        self.use_dynamic = use_dynamic
        if use_dynamic:
            self.shift_est = ShiftEstimator(window_size=48, warmup_steps=2)
            self.dyn_sched = DynamicScheduler(
                base_lr=params['base_lr'], lr_scale=params.get('lr_scale', 2.0),
                gate_scale=params['gate_scale'], threshold=params['threshold'])
        if use_agri_loss:
            self.criterion = AgriTTALoss().to(DEVICE)
        else:
            self.criterion = None
        self.p = params

    def _gm(self):
        if self.use_dynamic:
            return self.dyn_sched.get_gate_multiplier(self.shift_est.estimate())
        return 1.0

    def forward(self, x):
        gm = self._gm()
        xr = self.gcm.input_up(F.gelu(self.gcm.input_down(x)))
        xc = x + (self.gcm.input_gate * gm) * xr
        yp = self.base_model(xc)
        yr = self.gcm.output_up(F.gelu(self.gcm.output_down(yp)))
        return yp + (self.gcm.output_gate * gm) * yr

    def adapt(self, x, y, n_steps):
        self.gcm.train()
        if self.use_dynamic:
            lr = self.dyn_sched.get_lr(self.shift_est.estimate())
            for pg in self.optimizer.param_groups:
                pg['lr'] = lr
        for _ in range(n_steps):
            self.optimizer.zero_grad()
            pred = self.forward(x)
            loss = self.criterion(pred, y)[0] if self.criterion else F.mse_loss(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(self.gcm.parameters(), self.p.get('grad_clip', 1.0))
            self.optimizer.step()
        if self.use_dynamic:
            self.shift_est.update(loss.item())
        self.gcm.eval()
        return loss.item()


def eval_gcm(base_model, method, batches, params, pre_epochs, adapt_steps,
              early_stop=False, patience=2):
    use_dyn = method in ('DynaTTA', 'AgriTTA_prog')
    use_agri = method in ('AgriTTA_prog',)
    adapter = GCMAdapter(base_model, params, use_dynamic=use_dyn, use_agri_loss=use_agri)

    # Pre-adapt
    if pre_epochs > 0:
        adapter.gcm.train()
        best_loss, no_imp = float('inf'), 0
        for ep in range(pre_epochs):
            ep_loss, cnt = 0, 0
            for x, y in batches:
                ep_loss += adapter.adapt(x, y, adapt_steps)
                cnt += 1
            ep_loss /= max(cnt, 1)
            if early_stop:
                if ep_loss < best_loss * 0.99:
                    best_loss, no_imp = ep_loss, 0
                else:
                    no_imp += 1
                    if no_imp >= patience:
                        break
        adapter.gcm.eval()

    # Predict-then-adapt
    all_p, all_t = [], []
    for x, y in batches:
        adapter.gcm.eval()
        with torch.no_grad():
            pred = adapter.forward(x).cpu().numpy()
        all_p.append(pred); all_t.append(y.cpu().numpy())
        adapter.adapt(x, y, adapt_steps)

    return np.concatenate(all_p), np.concatenate(all_t)


def run_station(model_name, sc_key, station, norm_params):
    """运行一个站的全部方法"""
    sc = SCENARIOS[sc_key]
    ckpt = sc['ckpt_fmt'](model_name, station)
    if not os.path.exists(ckpt):
        return None

    test_npy = os.path.join(sc['npy_dir'], f'{station}_test.npy')
    base_model = load_model(model_name, ckpt)
    loader = DataLoader(NpyDataset(test_npy, LOOKBACK, HORIZON),
                        batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    batches = [(x.to(DEVICE), y.to(DEVICE)) for x, y in loader]

    results = {}

    # Base
    pp, tt = [], []
    with torch.no_grad():
        for x, y in batches:
            pp.append(base_model(x).cpu().numpy()); tt.append(y.cpu().numpy())
    m = evaluate_predictions(np.concatenate(pp), np.concatenate(tt))
    mr = evaluate_with_denorm(np.concatenate(pp), np.concatenate(tt), norm_params, 'Ta', 0)
    results['Base'] = {'MSE': m['MSE'], 'R2': m['R2'], 'RMSE_real': mr['RMSE']}

    # RevIN
    revin = RevINWrapper(base_model, num_features=4, affine=False).to(DEVICE)
    pp, tt = [], []
    with torch.no_grad():
        for x, y in batches:
            pp.append(revin(x).cpu().numpy()); tt.append(y.cpu().numpy())
    m = evaluate_predictions(np.concatenate(pp), np.concatenate(tt))
    mr = evaluate_with_denorm(np.concatenate(pp), np.concatenate(tt), norm_params, 'Ta', 0)
    results['RevIN'] = {'MSE': m['MSE'], 'R2': m['R2'], 'RMSE_real': mr['RMSE']}
    del revin

    # TAFAS (aggressive, pre=2, steps=3)
    p, t = eval_gcm(base_model, 'TAFAS', batches, AGGRESSIVE_PARAMS, pre_epochs=2, adapt_steps=3)
    m = evaluate_predictions(p, t)
    mr = evaluate_with_denorm(p, t, norm_params, 'Ta', 0)
    results['TAFAS'] = {'MSE': m['MSE'], 'R2': m['R2'], 'RMSE_real': mr['RMSE']}

    # DynaTTA (aggressive, pre=2, steps=3)
    p, t = eval_gcm(base_model, 'DynaTTA', batches, AGGRESSIVE_PARAMS, pre_epochs=2, adapt_steps=3)
    m = evaluate_predictions(p, t)
    mr = evaluate_with_denorm(p, t, norm_params, 'Ta', 0)
    results['DynaTTA'] = {'MSE': m['MSE'], 'R2': m['R2'], 'RMSE_real': mr['RMSE']}

    # AgriTTA_progressive (aggressive, pre=5 max, steps=3, early_stop)
    p, t = eval_gcm(base_model, 'AgriTTA_prog', batches, AGGRESSIVE_PARAMS,
                     pre_epochs=5, adapt_steps=3, early_stop=True, patience=2)
    m = evaluate_predictions(p, t)
    mr = evaluate_with_denorm(p, t, norm_params, 'Ta', 0)
    results['AgriTTA'] = {'MSE': m['MSE'], 'R2': m['R2'], 'RMSE_real': mr['RMSE']}

    del base_model; torch.cuda.empty_cache()
    return results


def main():
    start = time.time()
    log("=" * 70)
    log("完整最终实验: 3模型 x 3场景 x 5方法")
    log("progressive策略 (pre=5max, early_stop, adapt_steps=3)")
    log("=" * 70)

    norm_params = load_norm_params(NORM_PATH)
    os.makedirs(RESULT_DIR, exist_ok=True)

    METHOD_ORDER = ['Base', 'RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA']
    SC_NAMES = {'A': '跨时段', 'B': '跨站点', 'C': '极端天气'}

    # 收集所有结果
    all_data = []  # list of {scenario, model, station, method, MSE, R2, RMSE_real}

    for sc_key in ['A', 'B', 'C']:
        sc = SCENARIOS[sc_key]
        log(f"\n{'='*60}")
        log(f"场景{sc_key}: {sc['name']} ({len(sc['stations'])}站)")
        log(f"{'='*60}")

        for model_name in MODELS:
            for station in sc['stations']:
                t0 = time.time()
                res = run_station(model_name, sc_key, station, norm_params)
                if res is None:
                    log(f"  {model_name}_{station}: SKIP")
                    continue

                base_mse = res['Base']['MSE']
                for method in METHOD_ORDER:
                    r = res[method]
                    imp = (base_mse - r['MSE']) / base_mse * 100 if method != 'Base' else 0
                    all_data.append({
                        'scenario': sc_key, 'model': model_name,
                        'station': station, 'method': method,
                        'MSE': r['MSE'], 'R2': r['R2'], 'RMSE_real': r['RMSE_real']
                    })

                best_method = min(METHOD_ORDER[1:], key=lambda m: res[m]['MSE'])
                best_imp = (base_mse - res[best_method]['MSE']) / base_mse * 100
                log(f"  {sc_key} | {model_name}_{station} | "
                    f"Base={base_mse:.4f} best={best_method}({best_imp:+.1f}%) | "
                    f"{time.time()-t0:.1f}s")

    # 保存
    import pandas as pd
    df = pd.DataFrame(all_data)
    df.to_csv(os.path.join(RESULT_DIR, 'final_results.csv'), index=False, encoding='utf-8-sig')

    # ============================================================
    # 汇总表
    # ============================================================
    log("\n" + "=" * 90)
    log("表4-3: 三场景MSE对比 (站均值, Horizon=24)")
    log("=" * 90)

    hdr = f"{'场景':<10} {'Model':<15}"
    for m in METHOD_ORDER:
        hdr += f" | {m:<15}"
    log(hdr)
    log("-" * len(hdr))

    summary = {}
    for sc_key in ['A', 'B', 'C']:
        for model_name in MODELS:
            parts = [f"{SC_NAMES[sc_key]:<10} {model_name:<15}"]
            for method in METHOD_ORDER:
                rows = df[(df['scenario']==sc_key) & (df['model']==model_name) & (df['method']==method)]
                if len(rows) > 0:
                    mse = rows['MSE'].mean()
                    r2 = rows['R2'].mean()
                    parts.append(f"{mse:.4f}/{r2:.4f} ")
                    summary[(sc_key, model_name, method)] = mse
                else:
                    parts.append(f"{'N/A':>15}")
            log(" | ".join(parts))
        log("")

    # 改进率表
    log("=" * 90)
    log("表4-4: 改进率 vs Base (%MSE降低)")
    log("=" * 90)

    hdr2 = f"{'场景':<10} {'Model':<15}"
    for m in METHOD_ORDER[1:]:
        hdr2 += f" | {m:<15}"
    log(hdr2)
    log("-" * len(hdr2))

    all_imps = {m: [] for m in METHOD_ORDER[1:]}
    for sc_key in ['A', 'B', 'C']:
        for model_name in MODELS:
            base_mse = summary.get((sc_key, model_name, 'Base'), 0)
            if base_mse == 0: continue
            parts = [f"{SC_NAMES[sc_key]:<10} {model_name:<15}"]
            for method in METHOD_ORDER[1:]:
                mse = summary.get((sc_key, model_name, method))
                if mse is not None:
                    imp = (base_mse - mse) / base_mse * 100
                    parts.append(f"{imp:+.2f}%          ")
                    all_imps[method].append(imp)
                else:
                    parts.append(f"{'N/A':>15}")
            log(" | ".join(parts))
        log("")

    # 平均
    parts = [f"{'平均':<10} {'':15}"]
    for m in METHOD_ORDER[1:]:
        if all_imps[m]:
            parts.append(f"{np.mean(all_imps[m]):+.2f}%          ")
        else:
            parts.append(f"{'N/A':>15}")
    log(" | ".join(parts))

    # RMSE表
    log("\n" + "=" * 90)
    log("表4-5: RMSE (°C)")
    log("=" * 90)
    for sc_key in ['A', 'B', 'C']:
        for model_name in MODELS:
            parts = [f"{SC_NAMES[sc_key]:<10} {model_name:<15}"]
            for method in METHOD_ORDER:
                rows = df[(df['scenario']==sc_key) & (df['model']==model_name) & (df['method']==method)]
                if len(rows) > 0:
                    parts.append(f"{rows['RMSE_real'].mean():.2f}C           ")
                else:
                    parts.append(f"{'N/A':>15}")
            log(" | ".join(parts))
        log("")

    # 方法排名
    log("=" * 90)
    log("表4-6: 方法综合排名")
    log("=" * 90)
    log(f"{'排名':<5} {'方法':<15} {'平均改进率':>12} {'场景A':>10} {'场景B':>10} {'场景C':>10}")
    log("-" * 65)

    method_scores = []
    for m in METHOD_ORDER[1:]:
        imps = all_imps[m]
        if imps:
            # 分场景
            imp_a = [all_imps[m][i] for i in range(len(all_imps[m])) if i < 3]
            imp_b = [all_imps[m][i] for i in range(len(all_imps[m])) if 3 <= i < 6]
            imp_c = [all_imps[m][i] for i in range(len(all_imps[m])) if i >= 6]
            method_scores.append((m, np.mean(imps),
                                   np.mean(imp_a) if imp_a else 0,
                                   np.mean(imp_b) if imp_b else 0,
                                   np.mean(imp_c) if imp_c else 0))

    method_scores.sort(key=lambda x: x[1], reverse=True)
    for rank, (m, avg, a, b, c) in enumerate(method_scores, 1):
        log(f"{rank:<5} {m:<15} {avg:>+11.2f}% {a:>+9.1f}% {b:>+9.1f}% {c:>+9.1f}%")

    total_time = time.time() - start
    log(f"\n{'='*70}")
    log(f"完成! 耗时 {total_time/60:.1f} min")
    log(f"结果: {RESULT_DIR}/final_results.csv")
    log(f"{'='*70}")


if __name__ == '__main__':
    main()
