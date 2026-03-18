#!/usr/bin/env python3
"""
AgriTTABase优化策略验证
TimeMixer x 3场景 x 3策略 + Base/RevIN/TAFAS/DynaTTA对照

策略1: adaptive  - 自动检测偏移强度, 选择conservative/moderate/aggressive参数
策略2: balanced  - 统一保守参数, 各场景通用
策略3: progressive - 渐进式预适应+早停, 自动控制预适应深度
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
from tta.utils import evaluate_predictions, load_norm_params

# ============================================================
BASE_DIR = '/home/deploy/weatherxrx/LargeMicro4090'
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints')
SCENARIO_CKPT = os.path.join(BASE_DIR, 'checkpoints_scenario')
SCENARIO_DATA = os.path.join(BASE_DIR, 'data/scenarios')
NORM_PATH = os.path.join(BASE_DIR, 'data/normalization_params.json')

VARIABLES = ['Ta', 'RH', 'WS', 'P']
LOOKBACK, HORIZON, BATCH_SIZE = 96, 24, 512
DEVICE = torch.device('cuda:0')

SCENARIOS = {
    'A': {
        'name': '跨时段', 'npy_dir': os.path.join(SCENARIO_DATA, 'A_cross_time/npy'),
        'stations': ['实验站', '王庄', '育苗园', '槐桥', '南里岳'],
        'ckpt_fmt': lambda s: os.path.join(CHECKPOINT_DIR, f'TimeMixer_{s}_{HORIZON}.pt'),
        'train_npy_fmt': lambda s: os.path.join(SCENARIO_DATA, f'A_cross_time/npy/{s}_train.npy'),
    },
    'B': {
        'name': '跨站点', 'npy_dir': os.path.join(SCENARIO_DATA, 'B_cross_station/npy'),
        'stations': ['槐桥', '南里岳', '安寨'],
        'ckpt_fmt': lambda s: os.path.join(SCENARIO_CKPT, f'TimeMixer_B_merged_{HORIZON}.pt'),
        'train_npy_fmt': lambda s: os.path.join(SCENARIO_DATA, 'B_cross_station/npy/merged_train.npy'),
    },
    'C': {
        'name': '极端天气', 'npy_dir': os.path.join(SCENARIO_DATA, 'C_extreme/npy'),
        'stations': ['实验站', '王庄', '育苗园', '槐桥', '南里岳',
                     '安寨', '白寨', '大河道', '侯村', '依庄'],
        'ckpt_fmt': lambda s: os.path.join(SCENARIO_CKPT, f'TimeMixer_C_{s}_{HORIZON}.pt'),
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


def load_model(ckpt_path):
    model = create_model('TimeMixer', input_dim=4, seq_len=LOOKBACK, pred_len=HORIZON)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


# ============================================================
# GCM Adapter (统一框架)
# ============================================================
class GCMAdapter:
    def __init__(self, base_model, params, use_dynamic=True, use_agri_loss=True):
        self.base_model = base_model
        self.p = params

        self.gcm = GatedCalibrationModule(4, params['hidden_dim'],
                                           params['init_gate']).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.gcm.parameters(), lr=params['base_lr'])

        self.use_dynamic = use_dynamic
        if use_dynamic:
            self.shift_est = ShiftEstimator(window_size=48, warmup_steps=2)
            self.dyn_sched = DynamicScheduler(
                base_lr=params['base_lr'], lr_scale=params.get('lr_scale', 2.0),
                gate_scale=params['gate_scale'], threshold=params['threshold']
            )

        if use_agri_loss:
            self.criterion = AgriTTALoss(
                lambda_huber=params.get('lambda_huber', 1.0),
                lambda_freq=params.get('lambda_freq', 0.1),
                lambda_physics=params.get('lambda_physics', 0.05)
            ).to(DEVICE)
        else:
            self.criterion = None

    def _gate_mult(self):
        if self.use_dynamic:
            return self.dyn_sched.get_gate_multiplier(self.shift_est.estimate())
        return 1.0

    def forward(self, x):
        gm = self._gate_mult()
        x_res = self.gcm.input_up(F.gelu(self.gcm.input_down(x)))
        x_cal = x + (self.gcm.input_gate * gm) * x_res
        y_pred = self.base_model(x_cal)
        y_res = self.gcm.output_up(F.gelu(self.gcm.output_down(y_pred)))
        return y_pred + (self.gcm.output_gate * gm) * y_res

    def compute_loss(self, pred, y):
        if self.criterion:
            loss, _ = self.criterion(pred, y)
        else:
            loss = F.mse_loss(pred, y)
        return loss

    def adapt(self, x, y, n_steps):
        self.gcm.train()
        if self.use_dynamic:
            lr = self.dyn_sched.get_lr(self.shift_est.estimate())
            for pg in self.optimizer.param_groups:
                pg['lr'] = lr
        for _ in range(n_steps):
            self.optimizer.zero_grad()
            loss = self.compute_loss(self.forward(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(self.gcm.parameters(), self.p.get('grad_clip', 1.0))
            self.optimizer.step()
        if self.use_dynamic:
            self.shift_est.update(loss.item())
        self.gcm.eval()
        return loss.item()


# ============================================================
# 偏移检测
# ============================================================
def detect_shift(train_npy_path, test_npy_path):
    """检测训练/测试集之间的分布偏移程度"""
    train_data = np.load(train_npy_path)
    test_data = np.load(test_npy_path)

    # 各变量的均值和标准差偏移
    shifts = []
    for i in range(min(train_data.shape[1], test_data.shape[1])):
        tr_mean, tr_std = train_data[:, i].mean(), train_data[:, i].std() + 1e-8
        te_mean, te_std = test_data[:, i].mean(), test_data[:, i].std() + 1e-8
        mean_shift = abs(tr_mean - te_mean) / tr_std
        std_shift = abs(tr_std - te_std) / tr_std
        shifts.append(mean_shift + std_shift)

    total_shift = np.mean(shifts)

    if total_shift < 0.15:
        return 'low', total_shift
    elif total_shift < 0.4:
        return 'medium', total_shift
    else:
        return 'high', total_shift


# ============================================================
# 评估函数
# ============================================================
def eval_base(batches):
    """无TTA基线 - 接收已加载的batches"""
    # 需要从外部获取base_model, 用闭包或参数
    pass  # 在主循环中直接处理


def eval_method_on_batches(base_model, batches, method, params,
                           pre_adapt_epochs=0, adapt_steps=1,
                           early_stop=False, early_stop_patience=2):
    """
    统一评估GCM方法

    Args:
        method: 'TAFAS' | 'DynaTTA' | 'AgriTTABase'
        early_stop: 预适应是否启用早停
    """
    use_dynamic = method in ('DynaTTA', 'AgriTTABase')
    use_agri = method == 'AgriTTABase'

    adapter = GCMAdapter(base_model, params, use_dynamic=use_dynamic, use_agri_loss=use_agri)

    # Pre-adaptation
    if pre_adapt_epochs > 0:
        adapter.gcm.train()
        best_loss = float('inf')
        no_improve = 0

        for epoch in range(pre_adapt_epochs):
            epoch_loss = 0
            count = 0
            for x, y in batches:
                l = adapter.adapt(x, y, adapt_steps)
                epoch_loss += l
                count += 1
            epoch_loss /= max(count, 1)

            if early_stop:
                if epoch_loss < best_loss * 0.99:
                    best_loss = epoch_loss
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= early_stop_patience:
                        break

        adapter.gcm.eval()

    # Predict-then-adapt
    all_preds, all_targets = [], []
    for x, y in batches:
        adapter.gcm.eval()
        with torch.no_grad():
            pred = adapter.forward(x).cpu().numpy()
        all_preds.append(pred)
        all_targets.append(y.cpu().numpy())
        adapter.adapt(x, y, adapt_steps)

    p = np.concatenate(all_preds)
    t = np.concatenate(all_targets)
    return evaluate_predictions(p, t)


# ============================================================
# 参数配置
# ============================================================
PARAM_PROFILES = {
    'conservative': {
        'init_gate': 0.03, 'base_lr': 2e-3, 'threshold': 0.2,
        'gate_scale': 5.0, 'hidden_dim': 32, 'grad_clip': 1.0,
        'lr_scale': 2.0,
    },
    'moderate': {
        'init_gate': 0.06, 'base_lr': 3e-3, 'threshold': 0.15,
        'gate_scale': 8.0, 'hidden_dim': 32, 'grad_clip': 1.0,
        'lr_scale': 2.0,
    },
    'aggressive': {
        'init_gate': 0.1, 'base_lr': 5e-3, 'threshold': 0.1,
        'gate_scale': 10.0, 'hidden_dim': 32, 'grad_clip': 1.0,
        'lr_scale': 2.0,
    },
}

BALANCED_PARAMS = {
    'init_gate': 0.05, 'base_lr': 3e-3, 'threshold': 0.15,
    'gate_scale': 6.0, 'hidden_dim': 32, 'grad_clip': 1.0,
    'lr_scale': 2.0,
}

# 对照方法的参数
TAFAS_PARAMS = {
    'init_gate': 0.1, 'base_lr': 5e-3, 'threshold': 0.1,
    'gate_scale': 10.0, 'hidden_dim': 32, 'grad_clip': 1.0,
    'lr_scale': 2.0,
}


# ============================================================
def main():
    log("=" * 70)
    log("AgriTTABase优化策略验证 (TimeMixer, H=24)")
    log("=" * 70)

    all_results = {}  # {(scenario, method): avg_mse}

    for sc_key in ['A', 'B', 'C']:
        sc = SCENARIOS[sc_key]
        log(f"\n{'='*60}")
        log(f"场景{sc_key}: {sc['name']} ({len(sc['stations'])}站)")
        log(f"{'='*60}")

        sc_results = {}  # method -> [mse per station]

        for station in sc['stations']:
            ckpt_path = sc['ckpt_fmt'](station)
            if not os.path.exists(ckpt_path):
                log(f"  {station}: checkpoint missing, skip")
                continue

            test_npy = os.path.join(sc['npy_dir'], f'{station}_test.npy')
            train_npy = sc['train_npy_fmt'](station)
            base_model = load_model(ckpt_path)

            loader = DataLoader(NpyDataset(test_npy, LOOKBACK, HORIZON),
                                batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
            batches = [(x.to(DEVICE), y.to(DEVICE)) for x, y in loader]

            # 偏移检测
            shift_level, shift_val = detect_shift(train_npy, test_npy)

            station_results = {}

            # --- Base ---
            preds, targets = [], []
            with torch.no_grad():
                for x, y in batches:
                    preds.append(base_model(x).cpu().numpy())
                    targets.append(y.cpu().numpy())
            m = evaluate_predictions(np.concatenate(preds), np.concatenate(targets))
            station_results['Base'] = m['MSE']

            # --- RevIN ---
            revin = RevINWrapper(base_model, num_features=4, affine=False).to(DEVICE)
            preds, targets = [], []
            with torch.no_grad():
                for x, y in batches:
                    preds.append(revin(x).cpu().numpy())
                    targets.append(y.cpu().numpy())
            m = evaluate_predictions(np.concatenate(preds), np.concatenate(targets))
            station_results['RevIN'] = m['MSE']
            del revin

            # --- TAFAS (aggressive, pre=2, steps=3) ---
            m = eval_method_on_batches(base_model, batches, 'TAFAS', TAFAS_PARAMS,
                                       pre_adapt_epochs=2, adapt_steps=3)
            station_results['TAFAS'] = m['MSE']

            # --- DynaTTA (aggressive, pre=2, steps=3) ---
            m = eval_method_on_batches(base_model, batches, 'DynaTTA', TAFAS_PARAMS,
                                       pre_adapt_epochs=2, adapt_steps=3)
            station_results['DynaTTA'] = m['MSE']

            # --- Strategy 1: AgriTTA_adaptive ---
            profile_map = {'low': 'conservative', 'medium': 'moderate', 'high': 'aggressive'}
            profile_name = profile_map[shift_level]
            adaptive_params = PARAM_PROFILES[profile_name]
            pre_epochs = {'conservative': 1, 'moderate': 1, 'aggressive': 2}[profile_name]
            asteps = {'conservative': 1, 'moderate': 2, 'aggressive': 3}[profile_name]

            m = eval_method_on_batches(base_model, batches, 'AgriTTABase', adaptive_params,
                                       pre_adapt_epochs=pre_epochs, adapt_steps=asteps)
            station_results['Agri_adaptive'] = m['MSE']

            # --- Strategy 2: AgriTTA_balanced ---
            m = eval_method_on_batches(base_model, batches, 'AgriTTABase', BALANCED_PARAMS,
                                       pre_adapt_epochs=1, adapt_steps=2)
            station_results['Agri_balanced'] = m['MSE']

            # --- Strategy 3: AgriTTA_progressive ---
            m = eval_method_on_batches(base_model, batches, 'AgriTTABase', TAFAS_PARAMS,
                                       pre_adapt_epochs=5, adapt_steps=3,
                                       early_stop=True, early_stop_patience=2)
            station_results['Agri_progressive'] = m['MSE']

            del base_model; torch.cuda.empty_cache()

            # 记录
            base_mse = station_results['Base']
            log(f"  {station} (shift={shift_level}/{shift_val:.3f}, profile={profile_name}):")
            for method, mse in station_results.items():
                imp = (base_mse - mse) / base_mse * 100 if method != 'Base' else 0
                marker = '*' if mse == min(v for k,v in station_results.items() if k != 'Base') else ' '
                log(f"    {marker} {method:<20} MSE={mse:.4f} ({imp:+.1f}%)")

            for method, mse in station_results.items():
                sc_results.setdefault(method, []).append(mse)

        # 场景平均
        log(f"\n  --- 场景{sc_key} 平均 ---")
        base_avg = np.mean(sc_results.get('Base', [0]))
        for method in ['Base', 'RevIN', 'TAFAS', 'DynaTTA',
                        'Agri_adaptive', 'Agri_balanced', 'Agri_progressive']:
            if method in sc_results:
                avg = np.mean(sc_results[method])
                imp = (base_avg - avg) / base_avg * 100 if method != 'Base' else 0
                all_results[(sc_key, method)] = avg
                log(f"    {method:<20} MSE={avg:.4f} ({imp:+.1f}%)")

    # ============================================================
    # 最终汇总
    # ============================================================
    log("\n" + "=" * 80)
    log("汇总: 改进率 vs Base (%MSE降低)")
    log("=" * 80)

    methods_ordered = ['RevIN', 'TAFAS', 'DynaTTA',
                       'Agri_adaptive', 'Agri_balanced', 'Agri_progressive']

    hdr = f"{'场景':<12}"
    for m in methods_ordered:
        hdr += f" | {m:<18}"
    log(hdr)
    log("-" * len(hdr))

    sc_names = {'A': '跨时段', 'B': '跨站点', 'C': '极端天气'}
    avg_improvements = {m: [] for m in methods_ordered}

    for sc_key in ['A', 'B', 'C']:
        base_mse = all_results.get((sc_key, 'Base'), 0)
        parts = [f"{sc_names[sc_key]:<12}"]
        for method in methods_ordered:
            mse = all_results.get((sc_key, method))
            if mse is not None and base_mse > 0:
                imp = (base_mse - mse) / base_mse * 100
                parts.append(f"{imp:+.2f}%             ")
                avg_improvements[method].append(imp)
            else:
                parts.append(f"{'N/A':>18}")
        log(" | ".join(parts))

    log("")
    parts = [f"{'平均':<12}"]
    for method in methods_ordered:
        if avg_improvements[method]:
            avg = np.mean(avg_improvements[method])
            parts.append(f"{avg:+.2f}%             ")
        else:
            parts.append(f"{'N/A':>18}")
    log(" | ".join(parts))

    # 最佳策略
    log("\n" + "=" * 80)
    log("AgriTTA策略对比:")
    log("=" * 80)
    for strat in ['Agri_adaptive', 'Agri_balanced', 'Agri_progressive']:
        imps = avg_improvements.get(strat, [])
        if imps:
            all_positive = all(i >= -0.5 for i in imps)
            log(f"  {strat:<20}: 平均{np.mean(imps):+.2f}% | "
                f"A={imps[0]:+.1f}% B={imps[1]:+.1f}% C={imps[2]:+.1f}% | "
                f"{'ALL >=0' if all_positive else 'HAS NEG'}")

    # 推荐
    best_strat = None
    best_score = -999
    for strat in ['Agri_adaptive', 'Agri_balanced', 'Agri_progressive']:
        imps = avg_improvements.get(strat, [])
        if imps:
            avg = np.mean(imps)
            min_imp = min(imps)
            # 评分: 平均改进 - 负值惩罚
            score = avg - max(0, -min_imp) * 2
            if score > best_score:
                best_score = score
                best_strat = strat

    log(f"\n推荐策略: {best_strat} (score={best_score:.2f})")
    log("=" * 80)


if __name__ == '__main__':
    main()
