"""
Agri-TTA-Base: 农业时序预测测试时自适应框架（基础版）

本文核心贡献。在DynaTTA基础上增加三个农业场景针对性设计：

1. 周期感知自适应调度 (PAAS)
   - FFT检测主导周期（如24h昼夜循环）
   - 以完整周期为单位积累数据再更新，避免周期内偏差误导适配

2. 多分量联合损失
   - Huber损失：对极端天气值鲁棒（替代MSE）
   - 频域损失：保持预测的周期结构一致性
   - 物理约束损失：软约束确保预测在物理合理范围内

3. 物理一致性约束
   - 标准化空间中约束 |pred| <= 4sigma（极端值惩罚）
   - 可扩展为真实物理约束（温度范围、风速非负等）

完整版 Agri-TTA-Full 在此基础上引入气象大模型上下文先验，将在后续实现。
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseTTA
from .tafas import GatedCalibrationModule, detect_dominant_period
from .dynatta import ShiftEstimator, DynamicScheduler


# ================================================================
# PeriodAwareScheduler (PAAS)
# ================================================================
class PeriodAwareScheduler:
    """
    周期感知自适应调度 (PAAS)

    核心思想：以检测到的主导周期为单位进行适配更新
    - 避免在周期内做更新（可能被周期内的自然波动误导）
    - 积累至少一个完整周期的观测后再做梯度更新

    实现细节：
    - 用FFT从首批数据检测主导周期 T（步数）
    - 设置 update_interval = ceil(T / batch_size)（批次单位）
    - 当 batch_size >> T 时，每批已涵盖多个完整周期，等效于每批更新
    """

    def __init__(self, default_period=48, min_period=12, max_period=96):
        """
        Args:
            default_period: 默认周期长度（步数），48 = 24h @ 30min分辨率
            min_period: 最小有效周期
            max_period: 最大有效周期
        """
        self.default_period = default_period
        self.min_period = min_period
        self.max_period = max_period
        self.detected_period = None
        self._call_count = 0

    def detect_period(self, x):
        """
        用FFT从输入序列检测主导周期

        Args:
            x: [B, L, D] 输入时序数据
        Returns:
            int: 检测到的主导周期（步数）
        """
        self.detected_period = detect_dominant_period(
            x, min_period=self.min_period, max_period=self.max_period
        )
        return self.detected_period

    @property
    def period(self):
        return self.detected_period if self.detected_period else self.default_period

    def should_update(self, batch_size):
        """
        判断是否应触发更新

        Args:
            batch_size: 当前缓冲区中的样本数
        Returns:
            bool
        """
        self._call_count += 1
        # 当积累的样本数 >= 一个周期，触发更新
        return batch_size >= self.period

    def reset(self):
        self.detected_period = None
        self._call_count = 0


# ================================================================
# AgriTTALoss - 多分量联合损失
# ================================================================
class AgriTTALoss(nn.Module):
    """
    Agri-TTA 多分量联合损失

    L_total = lambda_huber * L_huber + lambda_freq * L_freq + lambda_physics * L_physics

    各分量作用：
    - L_huber: 对极端天气异常值鲁棒（相比MSE对大误差惩罚更温和）
    - L_freq:  保持预测与真值的频谱结构一致（保护周期特征）
    - L_physics: 惩罚物理不合理的预测值（标准化空间中超出 +-4sigma）
    """

    def __init__(self, lambda_huber=1.0, lambda_freq=0.1, lambda_physics=0.05,
                 huber_delta=1.0, freq_k=12):
        """
        Args:
            lambda_huber: Huber损失权重
            lambda_freq: 频域损失权重
            lambda_physics: 物理约束损失权重
            huber_delta: Huber损失阈值
            freq_k: 频域损失保留的频率分量数
        """
        super().__init__()
        self.lambda_huber = lambda_huber
        self.lambda_freq = lambda_freq
        self.lambda_physics = lambda_physics
        self.huber_delta = huber_delta
        self.freq_k = freq_k

    def huber_loss(self, pred, true):
        """
        Huber损失（SmoothL1变体）
        |e| <= delta: 0.5 * e^2
        |e| >  delta: delta * (|e| - 0.5 * delta)
        """
        return F.smooth_l1_loss(pred, true, beta=self.huber_delta)

    def frequency_loss(self, pred, true):
        """
        频域损失：保持频谱幅值一致性

        对目标变量（Ta, idx=0）的预测序列做rfft，
        比较前K个频率分量的幅值差异
        """
        # pred, true: [B, H, D]
        # 取目标变量
        pred_ta = pred[:, :, 0]  # [B, H]
        true_ta = true[:, :, 0]  # [B, H]

        H = pred_ta.shape[1]
        if H < 4:
            return torch.tensor(0.0, device=pred.device)

        pred_fft = torch.fft.rfft(pred_ta, dim=1)  # [B, H//2+1]
        true_fft = torch.fft.rfft(true_ta, dim=1)  # [B, H//2+1]

        pred_mag = torch.abs(pred_fft)
        true_mag = torch.abs(true_fft)

        # 保留前K个频率（排除直流）
        K = min(pred_mag.shape[1], self.freq_k + 1)
        loss = F.mse_loss(pred_mag[:, 1:K], true_mag[:, 1:K])

        return loss

    def physics_loss(self, pred):
        """
        物理一致性约束

        在标准化空间中，正常气象值应在 [-4, 4] sigma范围内。
        超出此范围的预测给予惩罚。

        实际物理含义（以Ta为例）：
        - 4 sigma = 4 * 10.82 = 43.3 度偏差
        - 即约束预测温度在 [-27, 60]°C 范围（合理）
        """
        # 惩罚标准化空间中绝对值超过4的预测
        extreme_penalty = F.relu(torch.abs(pred) - 4.0).pow(2).mean()
        return extreme_penalty

    def forward(self, pred, true):
        """
        计算总损失

        Args:
            pred: [B, H, D] 预测值
            true: [B, H, D] 真值
        Returns:
            total_loss: 标量
            components: dict，各分量值（用于日志记录）
        """
        l_huber = self.huber_loss(pred, true)

        if pred.shape[1] >= 4:
            l_freq = self.frequency_loss(pred, true)
        else:
            l_freq = torch.tensor(0.0, device=pred.device)

        l_physics = self.physics_loss(pred)

        total = (self.lambda_huber * l_huber +
                 self.lambda_freq * l_freq +
                 self.lambda_physics * l_physics)

        components = {
            'l_huber': l_huber.item(),
            'l_freq': l_freq.item(),
            'l_physics': l_physics.item(),
        }
        return total, components


# ================================================================
# AgriTTABase
# ================================================================
class AgriTTABase(BaseTTA):
    """
    Agri-TTA Base: 农业时序预测测试时自适应框架（基础版）

    = DynaTTA (动态偏移估计 + 自适应学习率 + 动态门控)
    + PAAS   (周期感知调度)
    + 多分量损失 (Huber + 频域 + 物理约束)

    在线适配流程：
    1. forward(x) → 动态门控校准 → 预测（同DynaTTA）
    2. adapt(x, y_true) →
       a. 数据进入PAAS缓冲区
       b. 当缓冲区积累≥一个周期的数据 → 触发更新
       c. 多分量损失计算 + 动态学习率 + 梯度更新GCM
       d. 更新偏移估计器
    """

    def __init__(self, base_model, input_dim,
                 hidden_dim=32,
                 base_lr=1e-3,
                 init_gate=0.01,
                 grad_clip=1.0,
                 # 偏移估计
                 window_size=48,
                 warmup_steps=2,
                 # 动态调度
                 lr_scale=2.0,
                 gate_scale=5.0,
                 threshold=0.3,
                 # PAAS
                 default_period=48,
                 # 损失权重
                 lambda_huber=1.0,
                 lambda_freq=0.1,
                 lambda_physics=0.05,
                 huber_delta=1.0,
                 freq_k=12):
        super().__init__(base_model)
        self.input_dim = input_dim
        self.grad_clip = grad_clip
        self._base_lr = base_lr

        # GCM
        self.gcm = GatedCalibrationModule(input_dim, hidden_dim, init_gate)

        # 偏移估计器
        self.shift_estimator = ShiftEstimator(
            window_size=window_size, warmup_steps=warmup_steps
        )

        # 动态调度器
        self.dynamic_scheduler = DynamicScheduler(
            base_lr=base_lr, lr_scale=lr_scale,
            gate_scale=gate_scale, threshold=threshold
        )

        # PAAS
        self.paas = PeriodAwareScheduler(default_period=default_period)

        # 多分量损失
        self.criterion = AgriTTALoss(
            lambda_huber=lambda_huber, lambda_freq=lambda_freq,
            lambda_physics=lambda_physics, huber_delta=huber_delta,
            freq_k=freq_k
        )

        # 优化器
        self.optimizer = torch.optim.Adam(self.gcm.parameters(), lr=base_lr)

        # PAAS内部缓冲区
        self._buffer_x = []
        self._buffer_y = []
        self._buffer_n = 0  # 缓冲区样本总数

        # 统计
        self._adapt_count = 0
        self._update_count = 0
        self._total_loss = 0.0
        self._shift_history = []
        self._lr_history = []
        self._loss_components_accum = {'l_huber': 0.0, 'l_freq': 0.0, 'l_physics': 0.0}

    def forward(self, x):
        """
        带动态门控的前向推理（同DynaTTA）

        首次调用时触发PAAS周期检测
        """
        # 首次调用：检测主导周期
        if self.paas.detected_period is None:
            self.paas.detect_period(x)

        # 动态门控倍率
        shift_mag = self.shift_estimator.estimate()
        gate_mult = self.dynamic_scheduler.get_gate_multiplier(shift_mag)

        # 输入校准
        x_res = self.gcm.input_up(F.gelu(self.gcm.input_down(x)))
        x_cal = x + (self.gcm.input_gate * gate_mult) * x_res

        # 源模型（不用no_grad，保留梯度链路给adapt）
        y_pred = self.base_model(x_cal)

        # 输出校准
        y_res = self.gcm.output_up(F.gelu(self.gcm.output_down(y_pred)))
        y_cal = y_pred + (self.gcm.output_gate * gate_mult) * y_res

        return y_cal

    def adapt(self, x, y_true):
        """
        在线自适应更新（PAAS + 多分量损失）

        数据进入缓冲区，当积累足够样本（≥ 一个检测到的主导周期）后触发更新。
        """
        self._adapt_count += 1

        # 首次触发周期检测
        if self.paas.detected_period is None:
            self.paas.detect_period(x)

        # 数据入缓冲
        self._buffer_x.append(x)
        self._buffer_y.append(y_true)
        self._buffer_n += x.shape[0]

        # PAAS：判断是否触发更新
        if not self.paas.should_update(self._buffer_n):
            return

        # === 触发更新 ===
        # 合并缓冲区
        buf_x = torch.cat(self._buffer_x, dim=0)
        buf_y = torch.cat(self._buffer_y, dim=0)

        # 若数据过大，随机采样子集
        max_samples = 1024
        if buf_x.shape[0] > max_samples:
            idx = torch.randperm(buf_x.shape[0], device=buf_x.device)[:max_samples]
            buf_x = buf_x[idx]
            buf_y = buf_y[idx]

        # 动态学习率
        shift_mag = self.shift_estimator.estimate()
        current_lr = self.dynamic_scheduler.get_lr(shift_mag)
        for pg in self.optimizer.param_groups:
            pg['lr'] = current_lr

        # 梯度更新
        self.gcm.train()
        self.optimizer.zero_grad()

        y_cal = self.forward(buf_x)
        loss, components = self.criterion(y_cal, buf_y)
        loss.backward()

        if self.grad_clip > 0:
            nn.utils.clip_grad_norm_(self.gcm.parameters(), self.grad_clip)

        self.optimizer.step()
        self.gcm.eval()

        # 更新偏移估计器
        loss_val = loss.item()
        self.shift_estimator.update(loss_val)

        # 记录统计
        self._update_count += 1
        self._total_loss += loss_val
        self._shift_history.append(shift_mag)
        self._lr_history.append(current_lr)
        for k, v in components.items():
            self._loss_components_accum[k] += v

        # 清空缓冲区
        self._buffer_x = []
        self._buffer_y = []
        self._buffer_n = 0

    def get_adapt_stats(self):
        n = max(self._update_count, 1)
        stats = {
            'adapt_count': self._adapt_count,
            'update_count': self._update_count,
            'avg_loss': self._total_loss / n,
            'input_gate': self.gcm.input_gate.item(),
            'output_gate': self.gcm.output_gate.item(),
            'detected_period': self.paas.period,
            # 损失分量均值
            'avg_l_huber': self._loss_components_accum['l_huber'] / n,
            'avg_l_freq': self._loss_components_accum['l_freq'] / n,
            'avg_l_physics': self._loss_components_accum['l_physics'] / n,
        }
        if self._shift_history:
            stats['avg_shift'] = float(np.mean(self._shift_history))
            stats['max_shift'] = float(np.max(self._shift_history))
        else:
            stats['avg_shift'] = 0.0
            stats['max_shift'] = 0.0
        if self._lr_history:
            stats['avg_lr'] = float(np.mean(self._lr_history))
        else:
            stats['avg_lr'] = self._base_lr
        return stats

    def reset(self):
        for m in self.gcm.modules():
            if isinstance(m, nn.Linear):
                if m in [self.gcm.input_up, self.gcm.output_up]:
                    nn.init.zeros_(m.weight)
                    nn.init.zeros_(m.bias)
                else:
                    nn.init.kaiming_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
        self.gcm.input_gate.data.fill_(0.01)
        self.gcm.output_gate.data.fill_(0.01)
        self.optimizer = torch.optim.Adam(self.gcm.parameters(), lr=self._base_lr)
        self.shift_estimator.reset()
        self.paas.reset()
        self._buffer_x = []
        self._buffer_y = []
        self._buffer_n = 0
        self._adapt_count = 0
        self._update_count = 0
        self._total_loss = 0.0
        self._shift_history = []
        self._lr_history = []
        self._loss_components_accum = {'l_huber': 0.0, 'l_freq': 0.0, 'l_physics': 0.0}

    @property
    def name(self):
        return "AgriTTABase"
