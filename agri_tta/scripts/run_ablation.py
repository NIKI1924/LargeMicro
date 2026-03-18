#!/usr/bin/env python3
"""
干净的消融实验: 同一脚本、逐步添加AgriTTA组件
场景C (极端天气) + 3模型 + 10站

消融链:
  A: Base (无TTA)
  B: +GCM (gate=0.01, lr=1e-3, steps=1, MSE) = TAFAS默认
  C: +优化参数 (gate=0.1, lr=5e-3, steps=3, MSE)
  D: +预适应 (pre_epochs=5, early_stop)
  E: +偏移感知损失 (shift>=0.15时用multi-loss) = AgriTTA完整版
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
from tta.utils import evaluate_predictions, evaluate_with_denorm, load_norm_params

BASE_DIR = '/home/deploy/weatherxrx/LargeMicro4090'
SCENARIO_CKPT = os.path.join(BASE_DIR, 'checkpoints_scenario')
SCENARIO_DATA = os.path.join(BASE_DIR, 'data/scenarios')
NORM_PATH = os.path.join(BASE_DIR, 'data/normalization_params.json')
RESULT_DIR = os.path.join(BASE_DIR, 'results/scenarios')

LOOKBACK, HORIZON, BATCH_SIZE = 96, 24, 512
DEVICE = torch.device('cuda:0')
MODELS = ['iTransformer', 'PatchTST', 'TimeMixer']
STATIONS = ['实验站', '王庄', '育苗园', '槐桥', '南里岳',
            '安寨', '白寨', '大河道', '侯村', '依庄']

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

def load_model(model_name, station):
    ckpt = os.path.join(SCENARIO_CKPT, f'{model_name}_C_{station}_{HORIZON}.pt')
    model = create_model(model_name, input_dim=4, seq_len=LOOKBACK, pred_len=HORIZON)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model

def loss_multi(pred, y):
    huber = F.smooth_l1_loss(pred, y, beta=1.0)
    pf = torch.fft.rfft(pred[:, :, 0], dim=1)
    tf = torch.fft.rfft(y[:, :, 0], dim=1)
    K = min(pf.shape[1], 13)
    freq = F.mse_loss(pf[:, 1:K].abs(), tf[:, 1:K].abs())
    pd = pred[:, 1:] - pred[:, :-1]
    td = y[:, 1:] - y[:, :-1]
    phys = F.mse_loss(pd, td)
    return huber + 0.1 * freq + 0.05 * phys


def run_ablation(base_model, batches, config):
    """
    统一消融函数
    config: dict with keys: gate, lr, steps, pre_epochs, early_stop, use_multi_loss
    """
    gate = config['gate']
    lr = config['lr']
    steps = config['steps']
    pre_epochs = config['pre_epochs']
    early_stop = config['early_stop']
    use_multi = config['use_multi_loss']

    gcm = GatedCalibrationModule(4, 32, init_gate=gate).to(DEVICE)
    opt = torch.optim.Adam(gcm.parameters(), lr=lr)

    def forward(x):
        xr = gcm.input_up(F.gelu(gcm.input_down(x)))
        xc = x + gcm.input_gate * xr
        yp = base_model(xc)
        yr = gcm.output_up(F.gelu(gcm.output_down(yp)))
        return yp + gcm.output_gate * yr

    def compute_loss(pred, y):
        return loss_multi(pred, y) if use_multi else F.mse_loss(pred, y)

    def adapt_step(x, y):
        gcm.train()
        for _ in range(steps):
            opt.zero_grad()
            loss = compute_loss(forward(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(gcm.parameters(), 1.0)
            opt.step()
        gcm.eval()
        return loss.item()

    # Pre-adaptation
    if pre_epochs > 0:
        gcm.train()
        best, noimp = float('inf'), 0
        for ep in range(pre_epochs):
            el, cnt = 0, 0
            for x, y in batches:
                el += adapt_step(x, y); cnt += 1
            el /= max(cnt, 1)
            if early_stop:
                if el < best * 0.98:
                    best, noimp = el, 0
                else:
                    noimp += 1
                    if noimp >= 2: break
        gcm.eval()

    # Predict-then-adapt
    all_p, all_t = [], []
    for x, y in batches:
        gcm.eval()
        with torch.no_grad():
            pred = forward(x).cpu().numpy()
        all_p.append(pred); all_t.append(y.cpu().numpy())
        adapt_step(x, y)

    del gcm, opt
    return np.concatenate(all_p), np.concatenate(all_t)


# 消融配置 (逐步添加组件)
ABLATIONS = {
    'A_Base': None,  # 特殊处理
    'B_+GCM默认': {
        'gate': 0.01, 'lr': 1e-3, 'steps': 1,
        'pre_epochs': 0, 'early_stop': False, 'use_multi_loss': False,
    },
    'C_+优化参数': {
        'gate': 0.10, 'lr': 5e-3, 'steps': 3,
        'pre_epochs': 0, 'early_stop': False, 'use_multi_loss': False,
    },
    'D_+预适应': {
        'gate': 0.10, 'lr': 5e-3, 'steps': 3,
        'pre_epochs': 5, 'early_stop': True, 'use_multi_loss': False,
    },
    'E_+偏移损失(AgriTTA)': {
        'gate': 0.10, 'lr': 5e-3, 'steps': 3,
        'pre_epochs': 5, 'early_stop': True, 'use_multi_loss': True,
    },
}


def main():
    start = time.time()
    log("=" * 70)
    log("消融实验: 场景C (极端天气) x 3模型 x 10站")
    log("A: Base → B: +GCM → C: +优化参数 → D: +预适应 → E: +偏移损失")
    log("=" * 70)

    norm_params = load_norm_params(NORM_PATH)
    os.makedirs(RESULT_DIR, exist_ok=True)
    all_data = []

    for model_name in MODELS:
        log(f"\n--- {model_name} ---")
        for station in STATIONS:
            ckpt = os.path.join(SCENARIO_CKPT, f'{model_name}_C_{station}_{HORIZON}.pt')
            if not os.path.exists(ckpt): continue

            test_npy = os.path.join(SCENARIO_DATA, f'C_extreme/npy/{station}_test.npy')
            base_model = load_model(model_name, station)
            loader = DataLoader(NpyDataset(test_npy, LOOKBACK, HORIZON),
                                batch_size=BATCH_SIZE, shuffle=False,
                                num_workers=0, pin_memory=True)
            batches = [(x.to(DEVICE), y.to(DEVICE)) for x, y in loader]
            t0 = time.time()

            results = {}
            for abl_name, config in ABLATIONS.items():
                if config is None:
                    # Base
                    pp, tt = [], []
                    with torch.no_grad():
                        for x, y in batches:
                            pp.append(base_model(x).cpu().numpy())
                            tt.append(y.cpu().numpy())
                    p, t = np.concatenate(pp), np.concatenate(tt)
                else:
                    p, t = run_ablation(base_model, batches, config)

                m = evaluate_predictions(p, t)
                mr = evaluate_with_denorm(p, t, norm_params, 'Ta', 0)
                results[abl_name] = (m['MSE'], m['R2'], mr['RMSE'])
                all_data.append({
                    'model': model_name, 'station': station,
                    'ablation': abl_name, 'MSE': m['MSE'],
                    'R2': m['R2'], 'RMSE_real': mr['RMSE']
                })

            del base_model; torch.cuda.empty_cache()

            base_mse = results['A_Base'][0]
            parts = []
            for name in ABLATIONS:
                mse = results[name][0]
                imp = (base_mse - mse) / base_mse * 100
                parts.append(f"{name.split('_')[0]}={imp:+.1f}%")
            log(f"  {station}: {' → '.join(parts)} | {time.time()-t0:.1f}s")

    # 保存
    import pandas as pd
    df = pd.DataFrame(all_data)
    df.to_csv(os.path.join(RESULT_DIR, 'ablation_results.csv'),
              index=False, encoding='utf-8-sig')

    # 汇总表
    log("\n" + "=" * 80)
    log("消融实验结果 (场景C, 10站均值)")
    log("=" * 80)

    abl_names = list(ABLATIONS.keys())
    hdr = f"{'Model':<15}"
    for a in abl_names:
        label = a.split('_', 1)[1] if '_' in a else a
        hdr += f" | {label:<18}"
    log(hdr); log("-" * len(hdr))

    model_avgs = {}
    for model_name in MODELS:
        parts = [f"{model_name:<15}"]
        for abl_name in abl_names:
            rows = df[(df['model']==model_name)&(df['ablation']==abl_name)]
            if len(rows)>0:
                mse = rows['MSE'].mean()
                model_avgs[(model_name, abl_name)] = mse
                parts.append(f"{mse:.4f}            ")
            else:
                parts.append(f"{'N/A':>18}")
        log(" | ".join(parts))

    # 改进率表
    log("\n" + "=" * 80)
    log("改进率 vs Base (%MSE降低)")
    log("=" * 80)

    hdr2 = f"{'Model':<15}"
    for a in abl_names[1:]:
        label = a.split('_', 1)[1]
        hdr2 += f" | {label:<18}"
    log(hdr2); log("-" * len(hdr2))

    for model_name in MODELS:
        bm = model_avgs.get((model_name, 'A_Base'), 0)
        if bm == 0: continue
        parts = [f"{model_name:<15}"]
        for abl_name in abl_names[1:]:
            mm = model_avgs.get((model_name, abl_name))
            if mm is not None:
                imp = (bm - mm) / bm * 100
                parts.append(f"{imp:+.2f}%            ")
            else:
                parts.append(f"{'N/A':>18}")
        log(" | ".join(parts))

    # 全模型平均
    log("")
    parts = [f"{'平均':<15}"]
    for abl_name in abl_names[1:]:
        imps = []
        for model_name in MODELS:
            bm = model_avgs.get((model_name, 'A_Base'), 0)
            mm = model_avgs.get((model_name, abl_name))
            if bm > 0 and mm is not None:
                imps.append((bm - mm) / bm * 100)
        if imps:
            parts.append(f"{np.mean(imps):+.2f}%            ")
    log(" | ".join(parts))

    # 增量贡献
    log("\n" + "=" * 80)
    log("各组件增量贡献 (3模型平均)")
    log("=" * 80)
    log(f"{'组件':<25} {'增量改进':>10} {'累计改进':>10}")
    log("-" * 50)

    prev_key = 'A_Base'
    for abl_name in abl_names:
        avg_mse = np.mean([model_avgs.get((m, abl_name), 0) for m in MODELS])
        base_mse = np.mean([model_avgs.get((m, 'A_Base'), 0) for m in MODELS])
        prev_mse = np.mean([model_avgs.get((m, prev_key), 0) for m in MODELS])

        cumul = (base_mse - avg_mse) / base_mse * 100 if abl_name != 'A_Base' else 0
        incr = (prev_mse - avg_mse) / base_mse * 100 if abl_name != 'A_Base' else 0

        label = abl_name.split('_', 1)[1] if '_' in abl_name else abl_name
        log(f"  {label:<23} {incr:+.2f}%     {cumul:+.2f}%")
        prev_key = abl_name

    log(f"\n完成! 耗时 {(time.time()-start)/60:.1f} min")
    log(f"结果: {RESULT_DIR}/ablation_results.csv")

if __name__ == '__main__':
    main()
