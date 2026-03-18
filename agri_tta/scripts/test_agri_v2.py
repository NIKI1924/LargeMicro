#!/usr/bin/env python3
"""
AgriTTAv2: 偏移感知自适应 - 完整实验
3模型 x 3场景, 对比 Base/RevIN/TAFAS/DynaTTA/AgriTTAv2

核心改进: 所有组件根据偏移强度自动调整
- 小偏移 → gate小/lr低/跳过预适应/纯MSE   (≈TAFAS行为)
- 大偏移 → gate大/lr高/完整预适应/多分量损失 (≈aggressive行为)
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


# ============================================================
# 偏移检测: 比较训练集/测试集统计量
# ============================================================
def compute_shift(train_npy_path, test_npy_path):
    """计算train/test之间各变量的统计偏移, 返回0~1"""
    tr = np.load(train_npy_path)
    te = np.load(test_npy_path)
    shifts = []
    for i in range(min(tr.shape[1], te.shape[1])):
        tr_m, tr_s = tr[:, i].mean(), tr[:, i].std() + 1e-8
        te_m, te_s = te[:, i].mean(), te[:, i].std() + 1e-8
        ms = abs(tr_m - te_m) / tr_s
        ss = abs(tr_s - te_s) / tr_s
        shifts.append(0.6 * ms + 0.4 * ss)
    raw = np.mean(shifts)
    return float(np.clip(2 / (1 + np.exp(-raw)) - 1, 0, 1)), raw


# ============================================================
# AgriTTAv2 评估器 (自包含)
# ============================================================
class AgriTTAv2Evaluator:
    """
    偏移感知自适应:
    - shift < 0.15 → conservative: gate=0.01, lr=5e-4, pre=0, MSE loss
    - shift > 0.50 → aggressive:   gate=0.15, lr=5e-3, pre=3, multi-loss
    - 中间 → 线性插值
    """

    # 参数范围
    MIN_GATE = 0.01;  MAX_GATE = 0.15
    MIN_LR   = 5e-4;  MAX_LR   = 5e-3
    SHIFT_LO = 0.15;  SHIFT_HI = 0.50

    def __init__(self, base_model, shift_mag):
        self.base_model = base_model
        self.shift_mag = shift_mag

        # 根据偏移计算参数
        self.eff_gate = self._interp(self.MIN_GATE, self.MAX_GATE)
        self.eff_lr = self._interp(self.MIN_LR, self.MAX_LR)
        self.pre_epochs = self._get_pre_epochs()
        self.adapt_steps = 1 if shift_mag < self.SHIFT_LO else (2 if shift_mag < self.SHIFT_HI else 3)
        self.use_multi_loss = shift_mag >= self.SHIFT_LO

        # GCM
        self.gcm = GatedCalibrationModule(4, 32, init_gate=self.eff_gate).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.gcm.parameters(), lr=self.eff_lr)

        # 损失
        self.agri_loss = AgriTTALoss().to(DEVICE) if self.use_multi_loss else None

    def _interp(self, lo, hi):
        if self.shift_mag <= self.SHIFT_LO: return lo
        if self.shift_mag >= self.SHIFT_HI: return hi
        r = (self.shift_mag - self.SHIFT_LO) / (self.SHIFT_HI - self.SHIFT_LO)
        return lo + r * (hi - lo)

    def _get_pre_epochs(self):
        if self.shift_mag < self.SHIFT_LO: return 0
        if self.shift_mag < self.SHIFT_HI: return 1
        return 3

    def forward(self, x):
        xr = self.gcm.input_up(F.gelu(self.gcm.input_down(x)))
        xc = x + self.eff_gate * xr
        yp = self.base_model(xc)
        yr = self.gcm.output_up(F.gelu(self.gcm.output_down(yp)))
        return yp + self.eff_gate * yr

    def _loss(self, pred, y):
        if self.agri_loss:
            l, _ = self.agri_loss(pred, y)
            return l
        return F.mse_loss(pred, y)

    def adapt_batch(self, x, y):
        self.gcm.train()
        for _ in range(self.adapt_steps):
            self.optimizer.zero_grad()
            loss = self._loss(self.forward(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(self.gcm.parameters(), 1.0)
            self.optimizer.step()
        self.gcm.eval()
        return loss.item()

    def run(self, batches):
        """完整评估: 预适应 → predict-then-adapt"""
        # Pre-adapt (with early stop)
        if self.pre_epochs > 0:
            self.gcm.train()
            best_loss, no_imp = float('inf'), 0
            for ep in range(self.pre_epochs):
                ep_loss, cnt = 0, 0
                for x, y in batches:
                    ep_loss += self.adapt_batch(x, y); cnt += 1
                ep_loss /= max(cnt, 1)
                if ep_loss < best_loss * 0.98:
                    best_loss, no_imp = ep_loss, 0
                else:
                    no_imp += 1
                    if no_imp >= 2: break
            self.gcm.eval()

        # Predict-then-adapt
        all_p, all_t = [], []
        for x, y in batches:
            self.gcm.eval()
            with torch.no_grad():
                pred = self.forward(x).cpu().numpy()
            all_p.append(pred); all_t.append(y.cpu().numpy())
            self.adapt_batch(x, y)

        return np.concatenate(all_p), np.concatenate(all_t)


# ============================================================
# TAFAS评估器 (aggressive参数, 作为对照)
# ============================================================
class TAFASEvaluator:
    def __init__(self, base_model):
        self.base_model = base_model
        self.gcm = GatedCalibrationModule(4, 32, init_gate=0.1).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.gcm.parameters(), lr=5e-3)

    def forward(self, x):
        xr = self.gcm.input_up(F.gelu(self.gcm.input_down(x)))
        xc = x + self.gcm.input_gate * xr
        yp = self.base_model(xc)
        yr = self.gcm.output_up(F.gelu(self.gcm.output_down(yp)))
        return yp + self.gcm.output_gate * yr

    def run(self, batches):
        # Pre-adapt 2 epochs
        self.gcm.train()
        best_loss, no_imp = float('inf'), 0
        for ep in range(2):
            for x, y in batches:
                self.optimizer.zero_grad()
                loss = F.mse_loss(self.forward(x), y)
                loss.backward()
                nn.utils.clip_grad_norm_(self.gcm.parameters(), 1.0)
                self.optimizer.step()
        self.gcm.eval()

        # Predict-then-adapt
        all_p, all_t = [], []
        for x, y in batches:
            self.gcm.eval()
            with torch.no_grad():
                pred = self.forward(x).cpu().numpy()
            all_p.append(pred); all_t.append(y.cpu().numpy())
            self.gcm.train()
            for _ in range(3):
                self.optimizer.zero_grad()
                loss = F.mse_loss(self.forward(x), y)
                loss.backward()
                nn.utils.clip_grad_norm_(self.gcm.parameters(), 1.0)
                self.optimizer.step()
            self.gcm.eval()
        return np.concatenate(all_p), np.concatenate(all_t)


# ============================================================
# DynaTTA评估器
# ============================================================
class DynaTTAEvaluator:
    def __init__(self, base_model):
        self.base_model = base_model
        self.gcm = GatedCalibrationModule(4, 32, init_gate=0.1).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.gcm.parameters(), lr=5e-3)
        from tta.dynatta import ShiftEstimator, DynamicScheduler
        self.shift_est = ShiftEstimator(window_size=48, warmup_steps=2)
        self.dyn_sched = DynamicScheduler(base_lr=5e-3, gate_scale=10.0, threshold=0.1)

    def forward(self, x):
        gm = self.dyn_sched.get_gate_multiplier(self.shift_est.estimate())
        xr = self.gcm.input_up(F.gelu(self.gcm.input_down(x)))
        xc = x + (self.gcm.input_gate * gm) * xr
        yp = self.base_model(xc)
        yr = self.gcm.output_up(F.gelu(self.gcm.output_down(yp)))
        return yp + (self.gcm.output_gate * gm) * yr

    def adapt_batch(self, x, y):
        self.gcm.train()
        lr = self.dyn_sched.get_lr(self.shift_est.estimate())
        for pg in self.optimizer.param_groups: pg['lr'] = lr
        for _ in range(3):
            self.optimizer.zero_grad()
            loss = F.mse_loss(self.forward(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(self.gcm.parameters(), 1.0)
            self.optimizer.step()
        self.shift_est.update(loss.item())
        self.gcm.eval()

    def run(self, batches):
        self.gcm.train()
        for ep in range(2):
            for x, y in batches:
                self.adapt_batch(x, y)
        self.gcm.eval()
        all_p, all_t = [], []
        for x, y in batches:
            self.gcm.eval()
            with torch.no_grad():
                pred = self.forward(x).cpu().numpy()
            all_p.append(pred); all_t.append(y.cpu().numpy())
            self.adapt_batch(x, y)
        return np.concatenate(all_p), np.concatenate(all_t)


# ============================================================
# Main
# ============================================================
def main():
    start = time.time()
    log("=" * 70)
    log("AgriTTAv2 完整实验: 3模型 x 3场景 x 5方法")
    log("=" * 70)

    norm_params = load_norm_params(NORM_PATH)
    os.makedirs(RESULT_DIR, exist_ok=True)

    METHOD_ORDER = ['Base', 'RevIN', 'TAFAS', 'DynaTTA', 'AgriTTAv2']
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

                shift_norm, shift_raw = compute_shift(train_npy, test_npy)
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

                # TAFAS
                ev = TAFASEvaluator(base_model)
                p, t = ev.run(batches)
                m = evaluate_predictions(p, t)
                mr = evaluate_with_denorm(p, t, norm_params, 'Ta', 0)
                results['TAFAS'] = (m['MSE'], m['R2'], mr['RMSE'])
                del ev

                # DynaTTA
                ev = DynaTTAEvaluator(base_model)
                p, t = ev.run(batches)
                m = evaluate_predictions(p, t)
                mr = evaluate_with_denorm(p, t, norm_params, 'Ta', 0)
                results['DynaTTA'] = (m['MSE'], m['R2'], mr['RMSE'])
                del ev

                # AgriTTAv2
                ev = AgriTTAv2Evaluator(base_model, shift_norm)
                p, t = ev.run(batches)
                m = evaluate_predictions(p, t)
                mr = evaluate_with_denorm(p, t, norm_params, 'Ta', 0)
                results['AgriTTAv2'] = (m['MSE'], m['R2'], mr['RMSE'])
                mode = 'conserv' if shift_norm < 0.15 else ('mid' if shift_norm < 0.5 else 'aggress')
                log(f"  {sc_key}|{model_name}_{station} shift={shift_norm:.3f}({mode}) "
                    f"gate={ev.eff_gate:.3f} lr={ev.eff_lr:.1e} pre={ev.pre_epochs} "
                    f"steps={ev.adapt_steps} loss={'multi' if ev.use_multi_loss else 'mse'}")
                del ev

                del base_model; torch.cuda.empty_cache()

                # 记录
                base_mse = results['Base'][0]
                best_m = min(METHOD_ORDER[1:], key=lambda m: results[m][0])
                best_imp = (base_mse - results[best_m][0]) / base_mse * 100
                log(f"  {sc_key}|{model_name}_{station} Base={base_mse:.4f} best={best_m}({best_imp:+.1f}%) "
                    f"| {time.time()-t0:.1f}s")

                for method in METHOD_ORDER:
                    mse, r2, rmse = results[method]
                    all_data.append({
                        'scenario': sc_key, 'model': model_name, 'station': station,
                        'method': method, 'MSE': mse, 'R2': r2, 'RMSE_real': rmse
                    })

    # ============================================================
    # 保存 & 汇总
    # ============================================================
    import pandas as pd
    df = pd.DataFrame(all_data)
    df.to_csv(os.path.join(RESULT_DIR, 'v2_results.csv'), index=False, encoding='utf-8-sig')

    log("\n" + "=" * 90)
    log("表: 改进率 vs Base (%MSE降低)")
    log("=" * 90)

    hdr = f"{'场景':<10} {'Model':<15}"
    for m in METHOD_ORDER[1:]:
        hdr += f" | {m:<14}"
    log(hdr)
    log("-" * len(hdr))

    all_imps = {m: [] for m in METHOD_ORDER[1:]}
    for sc_key in ['A', 'B', 'C']:
        for model_name in MODELS:
            base_rows = df[(df['scenario']==sc_key)&(df['model']==model_name)&(df['method']=='Base')]
            if len(base_rows)==0: continue
            base_mse = base_rows['MSE'].mean()
            parts = [f"{SC_NAMES[sc_key]:<10} {model_name:<15}"]
            for method in METHOD_ORDER[1:]:
                rows = df[(df['scenario']==sc_key)&(df['model']==model_name)&(df['method']==method)]
                if len(rows)>0:
                    mse = rows['MSE'].mean()
                    imp = (base_mse - mse) / base_mse * 100
                    parts.append(f"{imp:+.2f}%         ")
                    all_imps[method].append(imp)
                else:
                    parts.append(f"{'N/A':>14}")
            log(" | ".join(parts))
        log("")

    parts = [f"{'平均':<10} {'':15}"]
    for m in METHOD_ORDER[1:]:
        if all_imps[m]:
            parts.append(f"{np.mean(all_imps[m]):+.2f}%         ")
    log(" | ".join(parts))

    # 方法排名
    log("\n" + "=" * 70)
    log("方法排名")
    log("=" * 70)
    for m in METHOD_ORDER[1:]:
        imps = all_imps[m]
        if imps:
            imp_a = np.mean(imps[:3])
            imp_b = np.mean(imps[3:6])
            imp_c = np.mean(imps[6:])
            has_neg = any(i < -0.5 for i in imps)
            log(f"  {m:<14} avg={np.mean(imps):+.2f}% | A={imp_a:+.1f}% B={imp_b:+.1f}% C={imp_c:+.1f}% | "
                f"{'HAS_NEG' if has_neg else 'ALL_OK'}")

    log(f"\n完成! 耗时 {(time.time()-start)/60:.1f} min")
    log(f"结果: {RESULT_DIR}/v2_results.csv")

if __name__ == '__main__':
    main()
