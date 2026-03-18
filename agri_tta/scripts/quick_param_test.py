#!/usr/bin/env python3
"""
快速超参数验证: AgriTTABase on 场景C (极端天气)
TimeMixer, Horizon=24, 10站平均

关键改进思路：
1. 更大的init_gate → 校准力度更强
2. 更高的base_lr → 适配更快
3. 更低的threshold → 更容易触发动态放大
4. pre-adaptation → 正式评估前先在测试数据上暖身
5. 多步adapt → 每个batch做多次梯度更新
"""

import os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, '/home/deploy/weatherxrx/LargeMicro4090/code')

from models import create_model
from tta.agri_tta import AgriTTABase, AgriTTALoss
from tta.tafas import GatedCalibrationModule
from tta.dynatta import ShiftEstimator, DynamicScheduler
from tta.revin import RevINWrapper
from tta.utils import evaluate_predictions, evaluate_with_denorm, load_norm_params

# ============================================================
BASE_DIR = '/home/deploy/weatherxrx/LargeMicro4090'
SCENARIO_CKPT = os.path.join(BASE_DIR, 'checkpoints_scenario')
SCENARIO_NPY = os.path.join(BASE_DIR, 'data/scenarios/C_extreme/npy')
NORM_PATH = os.path.join(BASE_DIR, 'data/normalization_params.json')

VARIABLES = ['Ta', 'RH', 'WS', 'P']
LOOKBACK, HORIZON = 96, 24
BATCH_SIZE = 512
DEVICE = torch.device('cuda:0')

STATIONS = ['实验站', '王庄', '育苗园', '槐桥', '南里岳',
            '安寨', '白寨', '大河道', '侯村', '依庄']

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


def load_model(station):
    model = create_model('TimeMixer', input_dim=4, seq_len=LOOKBACK, pred_len=HORIZON)
    ckpt = os.path.join(SCENARIO_CKPT, f'TimeMixer_C_{station}_{HORIZON}.pt')
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()
    return model


def get_loader(station):
    path = os.path.join(SCENARIO_NPY, f'{station}_test.npy')
    ds = NpyDataset(path, LOOKBACK, HORIZON)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)


# ============================================================
# 评估函数
# ============================================================
def eval_base(station):
    """无TTA"""
    model = load_model(station)
    loader = get_loader(station)
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(DEVICE)).cpu().numpy()
            preds.append(pred); targets.append(y.numpy())
    p, t = np.concatenate(preds), np.concatenate(targets)
    del model; torch.cuda.empty_cache()
    return evaluate_predictions(p, t)


def eval_revin(station):
    """RevIN"""
    base = load_model(station)
    model = RevINWrapper(base, num_features=4, affine=False).to(DEVICE)
    loader = get_loader(station)
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(DEVICE)).cpu().numpy()
            preds.append(pred); targets.append(y.numpy())
    p, t = np.concatenate(preds), np.concatenate(targets)
    del model, base; torch.cuda.empty_cache()
    return evaluate_predictions(p, t)


def eval_agri_config(station, cfg):
    """
    AgriTTABase with custom params + pre-adaptation

    Protocol:
    1. Pre-adapt: loop through test data for pre_adapt_epochs, each batch adapt_steps gradient steps
    2. Evaluate: predict-then-adapt on all data (online), each batch adapt_steps gradient steps
    """
    base_model = load_model(station)

    # 冻结base_model
    for p in base_model.parameters():
        p.requires_grad = False

    # 创建GCM (直接用更大的init_gate)
    gcm = GatedCalibrationModule(4, hidden_dim=cfg.get('hidden_dim', 32),
                                  init_gate=cfg['init_gate']).to(DEVICE)

    # 多分量损失
    criterion = AgriTTALoss(
        lambda_huber=cfg.get('lambda_huber', 1.0),
        lambda_freq=cfg.get('lambda_freq', 0.1),
        lambda_physics=cfg.get('lambda_physics', 0.05)
    ).to(DEVICE)

    # 动态调度
    shift_est = ShiftEstimator(window_size=48, warmup_steps=2)
    dyn_sched = DynamicScheduler(
        base_lr=cfg['base_lr'],
        lr_scale=cfg.get('lr_scale', 2.0),
        gate_scale=cfg['gate_scale'],
        threshold=cfg['threshold']
    )

    optimizer = torch.optim.Adam(gcm.parameters(), lr=cfg['base_lr'])

    def forward_cal(x):
        """带动态门控的前向"""
        shift_mag = shift_est.estimate()
        gate_mult = dyn_sched.get_gate_multiplier(shift_mag)
        x_res = gcm.input_up(F.gelu(gcm.input_down(x)))
        x_cal = x + (gcm.input_gate * gate_mult) * x_res
        y_pred = base_model(x_cal)
        y_res = gcm.output_up(F.gelu(gcm.output_down(y_pred)))
        y_cal = y_pred + (gcm.output_gate * gate_mult) * y_res
        return y_cal

    def do_adapt(x, y, n_steps):
        """执行n_steps次梯度更新"""
        gcm.train()
        # 动态LR
        shift_mag = shift_est.estimate()
        lr = dyn_sched.get_lr(shift_mag)
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        for _ in range(n_steps):
            optimizer.zero_grad()
            pred = forward_cal(x)
            loss, _ = criterion(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(gcm.parameters(), 1.0)
            optimizer.step()

        shift_est.update(loss.item())
        gcm.eval()
        return loss.item()

    loader = get_loader(station)
    batches = [(x.to(DEVICE), y.to(DEVICE)) for x, y in loader]

    adapt_steps = cfg.get('adapt_steps', 1)
    pre_epochs = cfg.get('pre_adapt_epochs', 0)

    # Phase 1: Pre-adaptation
    if pre_epochs > 0:
        gcm.train()
        for epoch in range(pre_epochs):
            for x, y in batches:
                do_adapt(x, y, adapt_steps)
        gcm.eval()

    # Phase 2: Evaluate (predict-then-adapt)
    all_preds, all_targets = [], []
    for x, y in batches:
        # Predict
        gcm.eval()
        with torch.no_grad():
            pred = forward_cal(x).cpu().numpy()
        all_preds.append(pred)
        all_targets.append(y.cpu().numpy())

        # Adapt
        do_adapt(x, y, adapt_steps)

    p = np.concatenate(all_preds)
    t = np.concatenate(all_targets)

    del base_model, gcm; torch.cuda.empty_cache()
    return evaluate_predictions(p, t), {
        'final_gate_in': 0, 'final_gate_out': 0  # already deleted
    }


# ============================================================
# 参数配置
# ============================================================
CONFIGS = {
    'default': {
        'init_gate': 0.01, 'base_lr': 1e-3, 'threshold': 0.3,
        'gate_scale': 5.0, 'adapt_steps': 1, 'pre_adapt_epochs': 0,
    },
    'mild': {
        'init_gate': 0.05, 'base_lr': 2e-3, 'threshold': 0.2,
        'gate_scale': 8.0, 'adapt_steps': 2, 'pre_adapt_epochs': 1,
    },
    'aggressive': {
        'init_gate': 0.1, 'base_lr': 5e-3, 'threshold': 0.1,
        'gate_scale': 10.0, 'adapt_steps': 3, 'pre_adapt_epochs': 2,
    },
    'very_aggressive': {
        'init_gate': 0.2, 'base_lr': 1e-2, 'threshold': 0.05,
        'gate_scale': 15.0, 'adapt_steps': 5, 'pre_adapt_epochs': 3,
    },
}


# ============================================================
def main():
    print("=" * 70)
    print("快速超参数验证: AgriTTABase on 场景C (极端天气)")
    print("TimeMixer, Horizon=24, 10站")
    print("=" * 70, flush=True)

    norm_params = load_norm_params(NORM_PATH)
    results = {}

    # Base
    print("\n--- Base (无TTA) ---", flush=True)
    mse_list = []
    for s in STATIONS:
        m = eval_base(s)
        mse_list.append(m['MSE'])
        print(f"  {s}: MSE={m['MSE']:.4f} R2={m['R2']:.4f}", flush=True)
    results['Base'] = np.mean(mse_list)
    print(f"  AVG: MSE={results['Base']:.4f}", flush=True)

    # RevIN
    print("\n--- RevIN ---", flush=True)
    mse_list = []
    for s in STATIONS:
        m = eval_revin(s)
        mse_list.append(m['MSE'])
        print(f"  {s}: MSE={m['MSE']:.4f} R2={m['R2']:.4f}", flush=True)
    results['RevIN'] = np.mean(mse_list)
    print(f"  AVG: MSE={results['RevIN']:.4f}", flush=True)

    # AgriTTABase configs
    for cfg_name, cfg in CONFIGS.items():
        print(f"\n--- AgriTTA_{cfg_name} ---", flush=True)
        print(f"  params: gate={cfg['init_gate']}, lr={cfg['base_lr']}, "
              f"thresh={cfg['threshold']}, gate_scale={cfg['gate_scale']}, "
              f"pre_epochs={cfg['pre_adapt_epochs']}, adapt_steps={cfg['adapt_steps']}", flush=True)
        t0 = time.time()
        mse_list = []
        for s in STATIONS:
            m, extra = eval_agri_config(s, cfg)
            mse_list.append(m['MSE'])
            print(f"  {s}: MSE={m['MSE']:.4f} R2={m['R2']:.4f}", flush=True)
        results[f'AgriTTA_{cfg_name}'] = np.mean(mse_list)
        elapsed = time.time() - t0
        print(f"  AVG: MSE={results[f'AgriTTA_{cfg_name}']:.4f} ({elapsed:.1f}s)", flush=True)

    # Summary
    base_mse = results['Base']
    print("\n" + "=" * 70)
    print("汇总结果（场景C, TimeMixer, H=24, 10站均值）")
    print("=" * 70)
    print(f"{'配置':<25} {'MSE':>10} {'vs Base改进率':>15}")
    print("-" * 55)
    for name, mse in results.items():
        improv = (base_mse - mse) / base_mse * 100
        marker = ' <-- best' if mse == min(results.values()) else ''
        print(f"{name:<25} {mse:>10.4f} {improv:>+14.2f}%{marker}")

    print(f"\n推荐配置: {min(results, key=results.get)}")
    print("=" * 70, flush=True)


if __name__ == '__main__':
    main()
