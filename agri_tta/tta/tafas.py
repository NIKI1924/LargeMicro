"""
TAFAS: Test-time Adaptation for Forecasting under Abrupt Shift (AAAI 2025)

核心组件：
1. GCM（Gated Calibration Module）- 门控校准模块
   - 输入校准器：低秩适配器，校准输入分布
   - 输出校准器：低秩适配器，校准输出分布
   - 门控参数初始化为接近0，确保初始时不影响源模型

2. PAAS（Period-Aware Adaptive Scheduling）- 周期感知调度
   - FFT检测主导周期
   - 以主导周期为单位积累数据后再更新

在线适配协议：
  predict-then-adapt — 先用当前GCM预测，再用真值更新GCM
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .base import BaseTTA


class GatedCalibrationModule(nn.Module):
    """
    门控校准模块 (GCM)
    在冻结源模型的基础上，添加轻量级的输入/输出校准网络

    结构：低秩适配器 + 可学习门控
    - adapter(x) = up(GELU(down(x)))
    - calibrate(x) = x + gate * adapter(x)
    - 初始化：up层零初始化，gate接近0 → 初始时为恒等映射
    """

    def __init__(self, input_dim, hidden_dim=32, init_gate=0.01):
        super().__init__()
        # 输入校准器
        self.input_down = nn.Linear(input_dim, hidden_dim)
        self.input_up = nn.Linear(hidden_dim, input_dim)

        # 输出校准器
        self.output_down = nn.Linear(input_dim, hidden_dim)
        self.output_up = nn.Linear(hidden_dim, input_dim)

        # 门控参数（初始化为接近0）
        self.input_gate = nn.Parameter(torch.ones(1) * init_gate)
        self.output_gate = nn.Parameter(torch.ones(1) * init_gate)

        # 零初始化up层 → adapter初始输出为0 → calibrate初始为恒等
        nn.init.zeros_(self.input_up.weight)
        nn.init.zeros_(self.input_up.bias)
        nn.init.zeros_(self.output_up.weight)
        nn.init.zeros_(self.output_up.bias)

    def calibrate_input(self, x):
        """输入校准: x_cal = x + gate * adapter(x)"""
        residual = self.input_up(F.gelu(self.input_down(x)))
        return x + self.input_gate * residual

    def calibrate_output(self, y):
        """输出校准: y_cal = y + gate * adapter(y)"""
        residual = self.output_up(F.gelu(self.output_down(y)))
        return y + self.output_gate * residual

    def param_count(self):
        """可训练参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def detect_dominant_period(x, min_period=4, max_period=None):
    """
    使用FFT检测时序的主导周期

    Args:
        x: [B, L, D] 或 [L, D] 或 [L]
        min_period: 最小有效周期（避免噪声频率）
        max_period: 最大有效周期
    Returns:
        int: 主导周期长度（步数）
    """
    # 归一化输入形状
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu()
    if x.dim() == 3:
        x = x.mean(dim=0)  # [L, D]
    if x.dim() == 2:
        x = x[:, 0]  # 取第一个变量 [L]

    L = len(x)
    if max_period is None:
        max_period = L // 2

    # FFT
    fft_result = torch.fft.rfft(x.float())
    magnitudes = torch.abs(fft_result)

    # 将频率索引转换为周期，过滤有效范围
    # freq_idx=k 对应周期 L/k
    magnitudes[0] = 0  # 排除直流分量

    # 只保留有效周期范围内的频率
    for k in range(1, len(magnitudes)):
        period = L / k
        if period < min_period or period > max_period:
            magnitudes[k] = 0

    if magnitudes.max() == 0:
        return 48  # 默认24小时（30分钟分辨率）

    dominant_freq_idx = torch.argmax(magnitudes).item()
    period = int(round(L / dominant_freq_idx)) if dominant_freq_idx > 0 else 48

    return max(period, min_period)


class TAFAS(BaseTTA):
    """
    TAFAS: Test-time Adaptation for Forecasting under Abrupt Shift

    在线适配流程：
    1. 冻结源模型参数
    2. 用GCM校准输入和输出
    3. 周期性地用到达的真值更新GCM参数

    使用方式：
        model = TAFAS(base_model, input_dim=4)
        # 在线循环：
        for x, y in test_stream:
            pred = model(x)           # 用当前GCM预测
            model.adapt(x, y_true)    # 用真值更新GCM
    """

    def __init__(self, base_model, input_dim,
                 hidden_dim=32,
                 lr=1e-3,
                 init_gate=0.01,
                 adapt_steps=1,
                 grad_clip=1.0):
        """
        Args:
            base_model: 冻结的预训练时序模型
            input_dim: 输入变量数（D维度）
            hidden_dim: GCM低秩适配器的隐藏维度
            lr: GCM的学习率
            init_gate: 门控初始值
            adapt_steps: 每次adapt调用的梯度步数
            grad_clip: 梯度裁剪阈值
        """
        super().__init__(base_model)
        self.input_dim = input_dim
        self.adapt_steps = adapt_steps
        self.grad_clip = grad_clip

        # GCM模块
        self.gcm = GatedCalibrationModule(input_dim, hidden_dim, init_gate)

        # 优化器：只更新GCM参数
        self.optimizer = torch.optim.Adam(self.gcm.parameters(), lr=lr)

        # 记录适配统计
        self._adapt_count = 0
        self._total_loss = 0.0

    def forward(self, x):
        """
        前向推理（带GCM校准）

        流程: calibrate_input(x) -> base_model -> calibrate_output(pred)

        注意：不在base_model上使用no_grad，因为adapt()需要梯度
        流过base_model到达input GCM。调用方在推理时用
        torch.no_grad()包裹即可。

        Args:
            x: [B, L, D] 输入时序
        Returns:
            [B, H, D] 校准后的预测
        """
        # Step 1: 输入校准
        x_cal = self.gcm.calibrate_input(x)

        # Step 2: 源模型推理（不用no_grad，保留梯度链路）
        y_pred = self.base_model(x_cal)

        # Step 3: 输出校准
        y_cal = self.gcm.calibrate_output(y_pred)

        return y_cal

    def adapt(self, x, y_true):
        """
        在线自适应更新

        用MSE(forward(x), y_true)的梯度更新GCM参数

        Args:
            x: [B, L, D] 输入
            y_true: [B, H, D] 真实目标值
        """
        self.gcm.train()

        for _ in range(self.adapt_steps):
            self.optimizer.zero_grad()

            # 前向（需要梯度）
            y_cal = self.forward(x)

            # 计算损失
            loss = F.mse_loss(y_cal, y_true)

            # 反向传播
            loss.backward()

            # 梯度裁剪
            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.gcm.parameters(), self.grad_clip)

            self.optimizer.step()

            self._adapt_count += 1
            self._total_loss += loss.item()

        self.gcm.eval()

    def get_adapt_stats(self):
        """获取适配统计信息"""
        avg_loss = self._total_loss / max(self._adapt_count, 1)
        return {
            'adapt_count': self._adapt_count,
            'avg_loss': avg_loss,
            'input_gate': self.gcm.input_gate.item(),
            'output_gate': self.gcm.output_gate.item(),
        }

    def reset(self):
        """重置GCM到初始状态（用于新站点/新实验）"""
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
        self.optimizer = torch.optim.Adam(self.gcm.parameters(),
                                          lr=self.optimizer.defaults['lr'])
        self._adapt_count = 0
        self._total_loss = 0.0

    @property
    def name(self):
        return "TAFAS"
