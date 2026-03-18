"""
DynaTTA: Dynamic Test-Time Adaptation (ICML 2025 Workshop Oral)

相对TAFAS的核心改进：
1. ShiftEstimator  — 基于预测误差历史实时估计分布偏移强度 m_t ∈ [0,1]
2. DynamicScheduler — 根据 m_t 动态调整学习率 η_t 和门控倍率 G_t
   - η_t = η_base × (1 + β × m_t)      偏移越大学习越快
   - G_t = 1 + γ × σ(m_t − τ)           偏移超过阈值才大幅放开门控

GCM结构复用TAFAS，不重复造轮子。
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseTTA
from .tafas import GatedCalibrationModule


# ================================================================
# ShiftEstimator
# ================================================================
class ShiftEstimator:
    """
    分布偏移强度估计器

    原理：
    - 维护预测误差的滑动窗口
    - 用近期误差与基线误差的比值估计偏移强度
    - baseline = 前warmup步误差的均值（代表无偏移时的正常水平）
    - shift = clip((recent / baseline - 1), 0, 1)

    输出 m_t ∈ [0, 1]：
    - 0: 无偏移（recent ≈ baseline）
    - 0.5: 中等偏移（recent ≈ 1.5× baseline）
    - 1.0: 强偏移（recent ≥ 2× baseline）
    """

    def __init__(self, window_size=48, warmup_steps=2):
        """
        Args:
            window_size: 滑动窗口大小（用于计算近期平均误差）
            warmup_steps: 前几步用于建立基线，期间shift=0
        """
        self.window_size = window_size
        self.warmup_steps = warmup_steps
        self.error_history = []
        self._baseline_error = None

    def update(self, error):
        """
        添加新的误差观测值

        Args:
            error: 当前batch的MSE loss值
        """
        self.error_history.append(error)

        # 前warmup步建立基线
        if len(self.error_history) <= self.warmup_steps:
            self._baseline_error = np.mean(self.error_history)

        # 限制历史长度
        max_len = self.window_size * 3
        if len(self.error_history) > max_len:
            self.error_history = self.error_history[-max_len:]

    def estimate(self):
        """
        估计当前偏移强度

        Returns:
            float: m_t ∈ [0, 1]
        """
        if self._baseline_error is None or len(self.error_history) < self.warmup_steps:
            return 0.0

        # 近期误差均值
        n = min(len(self.error_history), self.window_size)
        recent_error = np.mean(self.error_history[-n:])

        # 偏移强度 = (recent / baseline - 1)，截断到[0, 1]
        ratio = recent_error / (self._baseline_error + 1e-8)
        shift = float(np.clip(ratio - 1.0, 0.0, 1.0))

        return shift

    def reset(self):
        self.error_history = []
        self._baseline_error = None


# ================================================================
# DynamicScheduler
# ================================================================
class DynamicScheduler:
    """
    根据偏移强度动态调整学习率和门控倍率

    学习率：η_t = η_base × (1 + β × m_t)
    - 无偏移时保持基础学习率
    - 偏移越大学习率越高，加速适应

    门控倍率：G_t = 1 + γ × σ((m_t - τ) × s)
    - sigmoid门控，以阈值τ为中心
    - 偏移低于阈值时倍率≈1（保持原始小门控）
    - 偏移超过阈值时倍率↑（放大校准力度）
    """

    def __init__(self, base_lr=1e-3,
                 lr_scale=2.0,
                 gate_scale=5.0,
                 threshold=0.3,
                 sigmoid_sharpness=10.0):
        """
        Args:
            base_lr: 基础学习率
            lr_scale: 学习率最大放大系数β
            gate_scale: 门控最大放大系数γ
            threshold: 偏移阈值τ
            sigmoid_sharpness: sigmoid陡峭程度
        """
        self.base_lr = base_lr
        self.lr_scale = lr_scale
        self.gate_scale = gate_scale
        self.threshold = threshold
        self.sigmoid_sharpness = sigmoid_sharpness

    def get_lr(self, shift_magnitude):
        """η_t = η_base × (1 + β × m_t)"""
        return self.base_lr * (1.0 + self.lr_scale * shift_magnitude)

    def get_gate_multiplier(self, shift_magnitude):
        """G_t = 1 + γ × σ((m_t − τ) × s)"""
        x = (shift_magnitude - self.threshold) * self.sigmoid_sharpness
        # 安全sigmoid
        x = float(np.clip(x, -20, 20))
        boost = 1.0 / (1.0 + math.exp(-x))
        return 1.0 + self.gate_scale * boost


# ================================================================
# DynaTTA
# ================================================================
class DynaTTA(BaseTTA):
    """
    DynaTTA: Dynamic Test-Time Adaptation

    在线适配流程（每个batch）：
    1. forward(x) → 用当前GCM+动态门控预测
    2. adapt(x, y_true) →
       a. 前向计算损失
       b. 更新偏移估计器
       c. 动态调整学习率
       d. 梯度下降更新GCM
    """

    def __init__(self, base_model, input_dim,
                 hidden_dim=32,
                 base_lr=1e-3,
                 init_gate=0.01,
                 adapt_steps=1,
                 grad_clip=1.0,
                 window_size=48,
                 warmup_steps=2,
                 lr_scale=2.0,
                 gate_scale=5.0,
                 threshold=0.3):
        """
        Args:
            base_model: 冻结的预训练时序模型
            input_dim: 输入变量数
            hidden_dim: GCM隐藏维度
            base_lr: 基础学习率
            init_gate: 门控初始值
            adapt_steps: 每次adapt的梯度步数
            grad_clip: 梯度裁剪阈值
            window_size: 偏移估计的滑动窗口大小
            warmup_steps: 偏移估计的预热步数
            lr_scale: 动态学习率放大系数
            gate_scale: 动态门控放大系数
            threshold: 偏移检测阈值
        """
        super().__init__(base_model)
        self.input_dim = input_dim
        self.adapt_steps = adapt_steps
        self.grad_clip = grad_clip
        self._base_lr = base_lr

        # GCM（复用TAFAS设计）
        self.gcm = GatedCalibrationModule(input_dim, hidden_dim, init_gate)

        # 偏移估计器
        self.shift_estimator = ShiftEstimator(
            window_size=window_size,
            warmup_steps=warmup_steps
        )

        # 动态调度器
        self.dynamic_scheduler = DynamicScheduler(
            base_lr=base_lr,
            lr_scale=lr_scale,
            gate_scale=gate_scale,
            threshold=threshold
        )

        # 优化器
        self.optimizer = torch.optim.Adam(self.gcm.parameters(), lr=base_lr)

        # 统计记录
        self._adapt_count = 0
        self._total_loss = 0.0
        self._shift_history = []
        self._lr_history = []

    def forward(self, x):
        """
        带动态门控的前向推理

        与TAFAS的区别：门控值会乘以动态倍率 G_t
        - 无偏移时 G_t ≈ 1.0，等效于TAFAS
        - 有偏移时 G_t > 1.0，校准力度增大

        gate_mult 是 Python float，不参与梯度计算（调度决策不可微）
        梯度正常流过 GCM 的 input_gate/output_gate 参数和线性层

        Args:
            x: [B, L, D]
        Returns:
            [B, H, D]
        """
        # 获取动态门控倍率
        shift_mag = self.shift_estimator.estimate()
        gate_mult = self.dynamic_scheduler.get_gate_multiplier(shift_mag)

        # 输入校准（手动计算，注入动态门控）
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
        在线自适应更新（带动态学习率）

        流程：
        1. 计算当前偏移估计 → 动态学习率
        2. 前向 → 损失
        3. 反向 → 更新GCM
        4. 用损失值更新偏移估计器（为下一步做准备）

        Args:
            x: [B, L, D]
            y_true: [B, H, D]
        """
        # 获取动态学习率
        shift_mag = self.shift_estimator.estimate()
        current_lr = self.dynamic_scheduler.get_lr(shift_mag)

        # 更新优化器学习率
        for pg in self.optimizer.param_groups:
            pg['lr'] = current_lr

        self.gcm.train()

        for _ in range(self.adapt_steps):
            self.optimizer.zero_grad()

            y_cal = self.forward(x)
            loss = F.mse_loss(y_cal, y_true)
            loss.backward()

            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.gcm.parameters(), self.grad_clip)

            self.optimizer.step()

            loss_val = loss.item()
            self._adapt_count += 1
            self._total_loss += loss_val

        # 用本次损失更新偏移估计器（因果：影响下一步的LR和门控）
        self.shift_estimator.update(loss_val)

        # 记录历史
        self._shift_history.append(shift_mag)
        self._lr_history.append(current_lr)

        self.gcm.eval()

    def get_adapt_stats(self):
        """获取适配统计"""
        avg_loss = self._total_loss / max(self._adapt_count, 1)
        stats = {
            'adapt_count': self._adapt_count,
            'avg_loss': avg_loss,
            'input_gate': self.gcm.input_gate.item(),
            'output_gate': self.gcm.output_gate.item(),
        }

        if self._shift_history:
            stats['avg_shift'] = float(np.mean(self._shift_history))
            stats['max_shift'] = float(np.max(self._shift_history))
            stats['final_shift'] = self._shift_history[-1]
        else:
            stats['avg_shift'] = 0.0
            stats['max_shift'] = 0.0
            stats['final_shift'] = 0.0

        if self._lr_history:
            stats['avg_lr'] = float(np.mean(self._lr_history))
        else:
            stats['avg_lr'] = self._base_lr

        return stats

    def reset(self):
        """重置到初始状态"""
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
        self._adapt_count = 0
        self._total_loss = 0.0
        self._shift_history = []
        self._lr_history = []

    @property
    def name(self):
        return "DynaTTA"
