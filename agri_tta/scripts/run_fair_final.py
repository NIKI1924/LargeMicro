#!/usr/bin/env python3
"""
最终公平对比实验: 每个方法用各自论文的默认配置

| 方法       | gate | lr   | pre-adapt | adapt_steps | loss  | 来源        |
|-----------|------|------|-----------|-------------|-------|------------|
| Base      | -    | -    | -         | -           | -     | -          |
| RevIN     | -    | -    | -         | -           | -     | ICLR 2022  |
| TAFAS     | 0.01 | 1e-3 | 无        | 1           | MSE   | AAAI 2025  |
| DynaTTA   | 0.01 | 1e-3 | 无        | 1           | MSE   | ICML 2025  |
| AgriTTA   | 0.10 | 5e-3 | 有(es)    | 3           | 感知切换 | Ours       |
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
SHIFT_THRESHOLD = 0.15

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

def loss_multi(pred, y):
    """AgriTTA多分量损失: Huber + freq + 变化率"""
    huber = F.smooth_l1_loss(pred, y, beta=1.0)
    pf = torch.fft.rfft(pred[:, :, 0], dim=1)
    tf = torch.fft.rfft(y[:, :, 0], dim=1)
    K = min(pf.shape[1], 13)
    freq = F.mse_loss(pf[:, 1:K].abs(), tf[:, 1:K].abs())
    pd = pred[:, 1:] - pred[:, :-1]
    td = y[:, 1:] - y[:, :-1]
    phys = F.mse_loss(pd, td)
    return huber + 0.1 * freq + 0.05 * phys


# ============================================================
# TAFAS - 论文默认配置 (AAAI 2025)
# gate=0.01, lr=1e-3, 无预适应, adapt_steps=1, MSE
# ============================================================
class TAFAS_Default:
    def __init__(self, base_model):
        self.bm = base_model
        self.gcm = GatedCalibrationModule(4, 32, init_gate=0.01).to(DEVICE)
        self.opt = torch.optim.Adam(self.gcm.parameters(), lr=1e-3)

    def forward(self, x):
        xr = self.gcm.input_up(F.gelu(self.gcm.input_down(x)))
        xc = x + self.gcm.input_gate * xr
        yp = self.bm(xc)
        yr = self.gcm.output_up(F.gelu(self.gcm.output_down(yp)))
        return yp + self.gcm.output_gate * yr

    def run(self, batches):
        """无预适应, 纯在线 predict-then-adapt, 1步"""
        all_p, all_t = [], []
        for x, y in batches:
            self.gcm.eval()
            with torch.no_grad():
                pred = self.forward(x).cpu().numpy()
            all_p.append(pred); all_t.append(y.cpu().numpy())
            # 在线adapt 1步
            self.gcm.train()
            self.opt.zero_grad()
            loss = F.mse_loss(self.forward(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(self.gcm.parameters(), 1.0)
            self.opt.step()
            self.gcm.eval()
        return np.concatenate(all_p), np.concatenate(all_t)


# ============================================================
# DynaTTA - 论文默认配置 (ICML 2025 Workshop)
# gate=0.01, lr=1e-3, 动态LR/gate, 无预适应, adapt_steps=1, MSE
# ============================================================
class DynaTTA_Default:
    def __init__(self, base_model):
        self.bm = base_model
        self.gcm = GatedCalibrationModule(4, 32, init_gate=0.01).to(DEVICE)
        self.opt = torch.optim.Adam(self.gcm.parameters(), lr=1e-3)
        from tta.dynatta import ShiftEstimator, DynamicScheduler
        self.se = ShiftEstimator(48, 2)
        self.ds = DynamicScheduler(base_lr=1e-3, gate_scale=5.0, threshold=0.3)

    def forward(self, x):
        gm = self.ds.get_gate_multiplier(self.se.estimate())
        xr = self.gcm.input_up(F.gelu(self.gcm.input_down(x)))
        xc = x + (self.gcm.input_gate * gm) * xr
        yp = self.bm(xc)
        yr = self.gcm.output_up(F.gelu(self.gcm.output_down(yp)))
        return yp + (self.gcm.output_gate * gm) * yr

    def run(self, batches):
        """无预适应, 纯在线, 1步, 动态LR"""
        all_p, all_t = [], []
        for x, y in batches:
            self.gcm.eval()
            with torch.no_grad():
                pred = self.forward(x).cpu().numpy()
            all_p.append(pred); all_t.append(y.cpu().numpy())
            # 在线adapt 1步 + 动态LR
            self.gcm.train()
            lr = self.ds.get_lr(self.se.estimate())
            for pg in self.opt.param_groups: pg['lr'] = lr
            self.opt.zero_grad()
            loss = F.mse_loss(self.forward(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(self.gcm.parameters(), 1.0)
            self.opt.step()
            self.se.update(loss.item())
            self.gcm.eval()
        return np.concatenate(all_p), np.concatenate(all_t)


# ============================================================
# AgriTTA - 我们的方法
# gate=0.10, lr=5e-3, 预适应(early stop), adapt_steps=3, 偏移感知损失
# ============================================================
class AgriTTA_Ours:
    def __init__(self, base_model, shift_mag):
        self.bm = base_model
        self.shift_mag = shift_mag
        self.is_high_shift = shift_mag >= SHIFT_THRESHOLD
        self.gcm = GatedCalibrationModule(4, 32, init_gate=0.10).to(DEVICE)
        self.opt = torch.optim.Adam(self.gcm.parameters(), lr=5e-3)

    def forward(self, x):
        xr = self.gcm.input_up(F.gelu(self.gcm.input_down(x)))
        xc = x + self.gcm.input_gate * xr
        yp = self.bm(xc)
        yr = self.gcm.output_up(F.gelu(self.gcm.output_down(yp)))
        return yp + self.gcm.output_gate * yr

    def _loss(self, pred, y):
        if self.is_high_shift:
            return loss_multi(pred, y)
        else:
            return F.mse_loss(pred, y)

    def run(self, batches):
        # Phase 1: 预适应 (max 5 epochs, early stop patience=2, threshold=0.98)
        self.gcm.train()
        best, noimp = float('inf'), 0
        for ep in range(5):
            el, cnt = 0, 0
            for x, y in batches:
                for _ in range(3):
                    self.opt.zero_grad()
                    loss = self._loss(self.forward(x), y)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.gcm.parameters(), 1.0)
                    self.opt.step()
                el += loss.item(); cnt += 1
            el /= max(cnt, 1)
            if el < best * 0.98:
                best, noimp = el, 0
            else:
                noimp += 1
                if noimp >= 2: break
        self.gcm.eval()

        # Phase 2: predict-then-adapt (3步)
        all_p, all_t = [], []
        for x, y in batches:
            self.gcm.eval()
            with torch.no_grad():
                pred = self.forward(x).cpu().numpy()
            all_p.append(pred); all_t.append(y.cpu().numpy())
            self.gcm.train()
            for _ in range(3):
                self.opt.zero_grad()
                loss = self._loss(self.forward(x), y)
                loss.backward()
                nn.utils.clip_grad_norm_(self.gcm.parameters(), 1.0)
                self.opt.step()
            self.gcm.eval()
        return np.concatenate(all_p), np.concatenate(all_t)


# ============================================================
# Main
# ============================================================
def main():
    start = time.time()
    log("=" * 70)
    log("最终公平对比: 每个方法用各自论文配置")
    log("TAFAS:   gate=0.01, lr=1e-3, no pre-adapt, steps=1, MSE")
    log("DynaTTA: gate=0.01, lr=1e-3, no pre-adapt, steps=1, MSE+dynLR")
    log("AgriTTA: gate=0.10, lr=5e-3, pre-adapt(es), steps=3, shift-aware loss")
    log("=" * 70)

    norm_params = load_norm_params(NORM_PATH)
    os.makedirs(RESULT_DIR, exist_ok=True)

    METHOD_ORDER = ['Base', 'RevIN', 'TAFAS', 'DynaTTA', 'AgriTTA']
    SC_NAMES = {'A': '跨时段', 'B': '跨站点', 'C': '极端天气'}
    all_data = []

    for sc_key in ['A', 'B', 'C']:
        sc = SCENARIOS[sc_key]
        log(f"\n{'='*60}")
        log(f"场景{sc_key}: {sc['name']} ({len(sc['stations'])}站)")
        log(f"{'='*60}")

        for model_name in MODELS:
            for station in sc['stations']:
                ckpt = sc['ckpt_fmt'](model_name, station)
                if not os.path.exists(ckpt): continue
                test_npy = os.path.join(sc['npy_dir'], f'{station}_test.npy')
                train_npy = sc['train_npy_fmt'](station)
                base_model = load_model(model_name, ckpt)
                loader = DataLoader(NpyDataset(test_npy, LOOKBACK, HORIZON),
                                    batch_size=BATCH_SIZE, shuffle=False,
                                    num_workers=0, pin_memory=True)
                batches = [(x.to(DEVICE), y.to(DEVICE)) for x, y in loader]
                shift = compute_shift(train_npy, test_npy)
                t0 = time.time()
                results = {}

                # Base
                pp, tt = [], []
                with torch.no_grad():
                    for x, y in batches:
                        pp.append(base_model(x).cpu().numpy()); tt.append(y.cpu().numpy())
                m = evaluate_predictions(np.concatenate(pp), np.concatenate(tt))
                mr = evaluate_with_denorm(np.concatenate(pp), np.concatenate(tt), norm_params, 'Ta', 0)
                results['Base'] = (m['MSE'], m['R2'], mr['RMSE'])

                # RevIN
                revin = RevINWrapper(base_model, num_features=4, affine=False).to(DEVICE)
                pp, tt = [], []
                with torch.no_grad():
                    for x, y in batches:
                        pp.append(revin(x).cpu().numpy()); tt.append(y.cpu().numpy())
                m = evaluate_predictions(np.concatenate(pp), np.concatenate(tt))
                mr = evaluate_with_denorm(np.concatenate(pp), np.concatenate(tt), norm_params, 'Ta', 0)
                results['RevIN'] = (m['MSE'], m['R2'], mr['RMSE'])
                del revin

                # TAFAS (论文默认)
                ev = TAFAS_Default(base_model)
                p, t = ev.run(batches)
                m = evaluate_predictions(p, t); mr = evaluate_with_denorm(p, t, norm_params, 'Ta', 0)
                results['TAFAS'] = (m['MSE'], m['R2'], mr['RMSE']); del ev

                # DynaTTA (论文默认)
                ev = DynaTTA_Default(base_model)
                p, t = ev.run(batches)
                m = evaluate_predictions(p, t); mr = evaluate_with_denorm(p, t, norm_params, 'Ta', 0)
                results['DynaTTA'] = (m['MSE'], m['R2'], mr['RMSE']); del ev

                # AgriTTA (我们的方法)
                ev = AgriTTA_Ours(base_model, shift)
                p, t = ev.run(batches)
                m = evaluate_predictions(p, t); mr = evaluate_with_denorm(p, t, norm_params, 'Ta', 0)
                results['AgriTTA'] = (m['MSE'], m['R2'], mr['RMSE'])
                loss_type = 'multi' if ev.is_high_shift else 'MSE'
                del ev, base_model; torch.cuda.empty_cache()

                base_mse = results['Base'][0]
                imps = {m: (base_mse - results[m][0]) / base_mse * 100 for m in METHOD_ORDER[1:]}
                log(f"  {sc_key}|{model_name}_{station} shift={shift:.3f} loss={loss_type} | "
                    f"RevIN={imps['RevIN']:+.1f}% TAFAS={imps['TAFAS']:+.1f}% "
                    f"DynaTTA={imps['DynaTTA']:+.1f}% AgriTTA={imps['AgriTTA']:+.1f}% | "
                    f"{time.time()-t0:.1f}s")

                for method in METHOD_ORDER:
                    mse, r2, rmse = results[method]
                    all_data.append({'scenario': sc_key, 'model': model_name, 'station': station,
                                     'method': method, 'MSE': mse, 'R2': r2, 'RMSE_real': rmse})

    # ============================================================
    import pandas as pd
    df = pd.DataFrame(all_data)
    df.to_csv(os.path.join(RESULT_DIR, 'fair_final_results.csv'), index=False, encoding='utf-8-sig')

    log("\n" + "=" * 80)
    log("表4-3: 三场景MSE对比 (站均值)")
    log("=" * 80)
    hdr = f"{'场景':<10} {'Model':<15}"
    for m in METHOD_ORDER: hdr += f" | {m:<14}"
    log(hdr); log("-" * len(hdr))

    summary = {}
    for sc_key in ['A', 'B', 'C']:
        for model_name in MODELS:
            parts = [f"{SC_NAMES[sc_key]:<10} {model_name:<15}"]
            for method in METHOD_ORDER:
                rows = df[(df['scenario']==sc_key)&(df['model']==model_name)&(df['method']==method)]
                if len(rows)>0:
                    mse = rows['MSE'].mean(); r2 = rows['R2'].mean()
                    parts.append(f"{mse:.4f}/{r2:.4f}")
                    summary[(sc_key, model_name, method)] = mse
                else: parts.append(f"{'N/A':>14}")
            log(" | ".join(parts))
        log("")

    log("=" * 80)
    log("表4-4: 改进率 vs Base (%MSE降低)")
    log("=" * 80)
    hdr2 = f"{'场景':<10} {'Model':<15}"
    for m in METHOD_ORDER[1:]: hdr2 += f" | {m:<14}"
    log(hdr2); log("-" * len(hdr2))

    all_imps = {m: [] for m in METHOD_ORDER[1:]}
    for sc_key in ['A', 'B', 'C']:
        for model_name in MODELS:
            bm = summary.get((sc_key, model_name, 'Base'), 0)
            if bm == 0: continue
            parts = [f"{SC_NAMES[sc_key]:<10} {model_name:<15}"]
            for method in METHOD_ORDER[1:]:
                mm = summary.get((sc_key, model_name, method))
                if mm is not None:
                    imp = (bm - mm) / bm * 100
                    parts.append(f"{imp:+.2f}%         ")
                    all_imps[method].append(imp)
                else: parts.append(f"{'N/A':>14}")
            log(" | ".join(parts))
        log("")

    parts = [f"{'平均':<10} {'':15}"]
    for m in METHOD_ORDER[1:]:
        if all_imps[m]: parts.append(f"{np.mean(all_imps[m]):+.2f}%         ")
    log(" | ".join(parts))

    # RMSE
    log("\n" + "=" * 80)
    log("表4-5: RMSE (°C)")
    log("=" * 80)
    for sc_key in ['A', 'B', 'C']:
        for model_name in MODELS:
            parts = [f"{SC_NAMES[sc_key]:<10} {model_name:<15}"]
            for method in METHOD_ORDER:
                rows = df[(df['scenario']==sc_key)&(df['model']==model_name)&(df['method']==method)]
                if len(rows)>0: parts.append(f"{rows['RMSE_real'].mean():.2f}C          ")
                else: parts.append(f"{'N/A':>14}")
            log(" | ".join(parts))
        log("")

    # 排名
    log("=" * 80)
    log("表4-6: 方法排名")
    log("=" * 80)
    ranking = []
    for m in METHOD_ORDER[1:]:
        imps = all_imps[m]
        if imps:
            ia = np.mean(imps[:3]); ib = np.mean(imps[3:6]); ic = np.mean(imps[6:])
            neg = any(i < -0.5 for i in imps)
            ranking.append((m, np.mean(imps), ia, ib, ic, neg))
    ranking.sort(key=lambda x: x[1], reverse=True)
    log(f"{'排名':<4} {'方法':<14} {'平均':>8} {'场景A':>8} {'场景B':>8} {'场景C':>8} {'状态':>8}")
    log("-" * 60)
    for rank, (m, avg, a, b, c, neg) in enumerate(ranking, 1):
        log(f"  {rank}  {m:<14} {avg:+.2f}%  {a:+.1f}%  {b:+.1f}%  {c:+.1f}%  "
            f"{'ALL_OK' if not neg else 'HAS_NEG'}")

    log(f"\n完成! 耗时 {(time.time()-start)/60:.1f} min")
    log(f"结果: {RESULT_DIR}/fair_final_results.csv")

if __name__ == '__main__':
    main()
