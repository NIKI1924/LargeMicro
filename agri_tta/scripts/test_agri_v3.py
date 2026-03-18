#!/usr/bin/env python3
"""
AgriTTAv3: 参数=TAFAS, 只切换损失函数
3模型 x 3场景, 对比 Base/RevIN/TAFAS/DynaTTA/AgriTTAv3(3变体)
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

# TAFAS统一参数 (所有GCM方法共用)
GATE = 0.10
LR = 5e-3
ADAPT_STEPS = 3
MAX_PRE_EPOCHS = 5
EARLY_STOP_PATIENCE = 2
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


# ============================================================
# 损失函数库
# ============================================================
def loss_mse(pred, y):
    return F.mse_loss(pred, y)

def loss_huber(pred, y):
    return F.smooth_l1_loss(pred, y, beta=1.0)

def loss_amse(pred, y, alpha=1.5):
    """非对称MSE: 低估惩罚更重"""
    error = pred - y
    weight = torch.where(error < 0, alpha, 1.0)
    return (weight * error ** 2).mean()

def loss_multi(pred, y):
    """多分量: Huber + freq + physics(变化率)"""
    huber = F.smooth_l1_loss(pred, y, beta=1.0)
    # 频域
    pf = torch.fft.rfft(pred[:, :, 0], dim=1)
    tf = torch.fft.rfft(y[:, :, 0], dim=1)
    K = min(pf.shape[1], 13)
    freq = F.mse_loss(pf[:, 1:K].abs(), tf[:, 1:K].abs())
    # 变化率约束
    pd = pred[:, 1:] - pred[:, :-1]
    td = y[:, 1:] - y[:, :-1]
    phys = F.mse_loss(pd, td)
    return huber + 0.1 * freq + 0.05 * phys


# ============================================================
# 统一GCM引擎 (参数完全固定, 只换损失函数)
# ============================================================
class GCMEngine:
    """所有GCM方法共用的引擎, 参数=TAFAS, 区别只在loss_fn"""

    def __init__(self, base_model, loss_fn):
        self.base_model = base_model
        self.loss_fn = loss_fn
        self.gcm = GatedCalibrationModule(4, 32, init_gate=GATE).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.gcm.parameters(), lr=LR)

    def forward(self, x):
        xr = self.gcm.input_up(F.gelu(self.gcm.input_down(x)))
        xc = x + self.gcm.input_gate * xr
        yp = self.base_model(xc)
        yr = self.gcm.output_up(F.gelu(self.gcm.output_down(yp)))
        return yp + self.gcm.output_gate * yr

    def _step(self, x, y):
        self.gcm.train()
        for _ in range(ADAPT_STEPS):
            self.optimizer.zero_grad()
            loss = self.loss_fn(self.forward(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(self.gcm.parameters(), 1.0)
            self.optimizer.step()
        self.gcm.eval()
        return loss.item()

    def run(self, batches):
        # Pre-adapt with early stop
        self.gcm.train()
        best, noimp = float('inf'), 0
        for ep in range(MAX_PRE_EPOCHS):
            el, cnt = 0, 0
            for x, y in batches:
                el += self._step(x, y); cnt += 1
            el /= max(cnt, 1)
            if el < best * 0.99:
                best, noimp = el, 0
            else:
                noimp += 1
                if noimp >= EARLY_STOP_PATIENCE: break
        self.gcm.eval()

        # Predict-then-adapt
        all_p, all_t = [], []
        for x, y in batches:
            self.gcm.eval()
            with torch.no_grad():
                pred = self.forward(x).cpu().numpy()
            all_p.append(pred); all_t.append(y.cpu().numpy())
            self._step(x, y)
        return np.concatenate(all_p), np.concatenate(all_t)


# ============================================================
# AgriTTAv3: 偏移感知损失切换
# ============================================================
class AgriTTAv3Engine:
    """参数=TAFAS, 根据shift选择loss"""

    def __init__(self, base_model, shift_mag, loss_low_fn, loss_high_fn):
        self.shift_mag = shift_mag
        self.is_high = shift_mag >= SHIFT_THRESHOLD
        self.loss_fn = loss_high_fn if self.is_high else loss_low_fn
        self.loss_label = 'high' if self.is_high else 'low'
        self.engine = GCMEngine(base_model, self.loss_fn)

    def run(self, batches):
        return self.engine.run(batches)


# ============================================================
# Main
# ============================================================
def main():
    start = time.time()
    log("=" * 70)
    log("AgriTTAv3: 参数=TAFAS, 只切换损失函数")
    log(f"gate={GATE}, lr={LR}, steps={ADAPT_STEPS}, pre={MAX_PRE_EPOCHS}(es), threshold={SHIFT_THRESHOLD}")
    log("=" * 70)

    norm_params = load_norm_params(NORM_PATH)
    os.makedirs(RESULT_DIR, exist_ok=True)

    # 方法定义: name -> (loss_fn 或 special)
    METHOD_ORDER = ['Base', 'RevIN', 'TAFAS', 'DynaTTA',
                    'v3_mse_multi', 'v3_amse_multi', 'v3_mse_huber']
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

                # TAFAS (= GCMEngine with MSE, baseline for all GCM methods)
                eng = GCMEngine(base_model, loss_mse)
                p, t = eng.run(batches)
                m = evaluate_predictions(p, t); mr = evaluate_with_denorm(p, t, norm_params, 'Ta', 0)
                results['TAFAS'] = (m['MSE'], m['R2'], mr['RMSE']); del eng

                # DynaTTA (= GCMEngine with MSE + dynamic LR/gate via ShiftEstimator)
                from tta.dynatta import ShiftEstimator as SE, DynamicScheduler as DS
                class DynEngine:
                    def __init__(self, bm):
                        self.bm = bm
                        self.gcm = GatedCalibrationModule(4, 32, init_gate=GATE).to(DEVICE)
                        self.opt = torch.optim.Adam(self.gcm.parameters(), lr=LR)
                        self.se = SE(48, 2); self.ds = DS(LR, gate_scale=10.0, threshold=0.1)
                    def forward(self, x):
                        gm = self.ds.get_gate_multiplier(self.se.estimate())
                        xr = self.gcm.input_up(F.gelu(self.gcm.input_down(x)))
                        xc = x + (self.gcm.input_gate * gm) * xr
                        yp = self.bm(xc)
                        yr = self.gcm.output_up(F.gelu(self.gcm.output_down(yp)))
                        return yp + (self.gcm.output_gate * gm) * yr
                    def _step(self, x, y):
                        self.gcm.train()
                        lr = self.ds.get_lr(self.se.estimate())
                        for pg in self.opt.param_groups: pg['lr'] = lr
                        for _ in range(ADAPT_STEPS):
                            self.opt.zero_grad()
                            loss = F.mse_loss(self.forward(x), y)
                            loss.backward()
                            nn.utils.clip_grad_norm_(self.gcm.parameters(), 1.0)
                            self.opt.step()
                        self.se.update(loss.item()); self.gcm.eval()
                        return loss.item()
                    def run(self, batches):
                        self.gcm.train()
                        best, noimp = float('inf'), 0
                        for ep in range(MAX_PRE_EPOCHS):
                            el, cnt = 0, 0
                            for x, y in batches: el += self._step(x, y); cnt += 1
                            el /= max(cnt,1)
                            if el < best*0.99: best, noimp = el, 0
                            else:
                                noimp += 1
                                if noimp >= EARLY_STOP_PATIENCE: break
                        self.gcm.eval()
                        all_p, all_t = [], []
                        for x, y in batches:
                            self.gcm.eval()
                            with torch.no_grad(): pred = self.forward(x).cpu().numpy()
                            all_p.append(pred); all_t.append(y.cpu().numpy())
                            self._step(x, y)
                        return np.concatenate(all_p), np.concatenate(all_t)

                dyn = DynEngine(base_model)
                p, t = dyn.run(batches)
                m = evaluate_predictions(p, t); mr = evaluate_with_denorm(p, t, norm_params, 'Ta', 0)
                results['DynaTTA'] = (m['MSE'], m['R2'], mr['RMSE']); del dyn

                # v3 variants
                for v3name, lfn_low, lfn_high in [
                    ('v3_mse_multi', loss_mse, loss_multi),
                    ('v3_amse_multi', loss_amse, loss_multi),
                    ('v3_mse_huber', loss_mse, loss_huber),
                ]:
                    v3 = AgriTTAv3Engine(base_model, shift, lfn_low, lfn_high)
                    p, t = v3.run(batches)
                    m = evaluate_predictions(p, t); mr = evaluate_with_denorm(p, t, norm_params, 'Ta', 0)
                    results[v3name] = (m['MSE'], m['R2'], mr['RMSE']); del v3

                del base_model; torch.cuda.empty_cache()

                base_mse = results['Base'][0]
                best_m = min(METHOD_ORDER[1:], key=lambda mm: results[mm][0])
                best_imp = (base_mse - results[best_m][0]) / base_mse * 100
                is_high = shift >= SHIFT_THRESHOLD
                log(f"  {sc_key}|{model_name}_{station} shift={shift:.3f}({'HIGH' if is_high else 'LOW'}) "
                    f"best={best_m}({best_imp:+.1f}%) | {time.time()-t0:.1f}s")

                for method in METHOD_ORDER:
                    mse, r2, rmse = results[method]
                    all_data.append({'scenario': sc_key, 'model': model_name, 'station': station,
                                     'method': method, 'MSE': mse, 'R2': r2, 'RMSE_real': rmse})

    # ============================================================
    import pandas as pd
    df = pd.DataFrame(all_data)
    df.to_csv(os.path.join(RESULT_DIR, 'v3_results.csv'), index=False, encoding='utf-8-sig')

    log("\n" + "=" * 100)
    log("改进率 vs Base (%MSE降低)")
    log("=" * 100)
    hdr = f"{'场景':<10} {'Model':<15}"
    for m in METHOD_ORDER[1:]: hdr += f" | {m:<15}"
    log(hdr); log("-" * len(hdr))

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
                    parts.append(f"{imp:+.2f}%          ")
                    all_imps[method].append(imp)
                else: parts.append(f"{'N/A':>15}")
            log(" | ".join(parts))
        log("")

    parts = [f"{'平均':<10} {'':15}"]
    for m in METHOD_ORDER[1:]:
        if all_imps[m]: parts.append(f"{np.mean(all_imps[m]):+.2f}%          ")
    log(" | ".join(parts))

    # 排名
    log("\n" + "=" * 80)
    log("方法排名 (平均改进率)")
    log("=" * 80)
    ranking = []
    for m in METHOD_ORDER[1:]:
        imps = all_imps[m]
        if imps:
            ia = np.mean(imps[:3]); ib = np.mean(imps[3:6]); ic = np.mean(imps[6:])
            neg = any(i < -0.5 for i in imps)
            ranking.append((m, np.mean(imps), ia, ib, ic, neg))
    ranking.sort(key=lambda x: x[1], reverse=True)
    for rank, (m, avg, a, b, c, neg) in enumerate(ranking, 1):
        log(f"  {rank}. {m:<16} avg={avg:+.2f}% | A={a:+.1f}% B={b:+.1f}% C={c:+.1f}% | "
            f"{'ALL_OK' if not neg else 'HAS_NEG'}")

    log(f"\n完成! 耗时 {(time.time()-start)/60:.1f} min")
    log(f"结果: {RESULT_DIR}/v3_results.csv")

if __name__ == '__main__':
    main()
