"""
Reversible Instance Normalization (RevIN)
论文: Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift (ICLR 2022)

核心思想：
- 输入端：对每个样本的时间维度做实例归一化（去除均值和方差）
- 输出端：用输入端的统计量恢复原始尺度
- 不需要在线参数更新，计算开销极低
"""

import torch
import torch.nn as nn
from .base import BaseTTA


class RevIN(nn.Module):
    """
    Reversible Instance Normalization
    可独立使用的归一化/反归一化模块
    """

    def __init__(self, num_features, eps=1e-5, affine=True):
        """
        Args:
            num_features: 变量数（D维度）
            eps: 防止除零
            affine: 是否使用可学习的仿射参数
        """
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

        # 缓存统计量，供denorm使用
        self._mean = None
        self._std = None

    def forward(self, x, mode='norm'):
        """
        Args:
            x: [B, L, D] 时序数据
            mode: 'norm' 归一化 | 'denorm' 反归一化
        Returns:
            归一化或反归一化后的张量 [B, L, D]
        """
        if mode == 'norm':
            return self._normalize(x)
        elif mode == 'denorm':
            return self._denormalize(x)
        else:
            raise ValueError(f"Unknown mode: {mode}, use 'norm' or 'denorm'")

    def _normalize(self, x):
        """实例归一化：去除每个样本在时间维度上的均值和标准差"""
        # x: [B, L, D]
        self._mean = x.mean(dim=1, keepdim=True).detach()  # [B, 1, D]
        self._std = (x.std(dim=1, keepdim=True) + self.eps).detach()  # [B, 1, D]

        x = (x - self._mean) / self._std

        if self.affine:
            x = x * self.affine_weight + self.affine_bias

        return x

    def _denormalize(self, x):
        """反归一化：恢复原始尺度"""
        if self._mean is None or self._std is None:
            raise RuntimeError("Must call normalize before denormalize")

        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps)

        x = x * self._std + self._mean

        return x


class RevINWrapper(BaseTTA):
    """
    RevIN包装器：将RevIN应用到任意预训练模型
    forward流程：RevIN.norm(x) -> base_model(x_norm) -> RevIN.denorm(pred)
    """

    def __init__(self, base_model, num_features, eps=1e-5, affine=False):
        """
        Args:
            base_model: 预训练的时序预测模型
            num_features: 输入变量数
            eps: RevIN的epsilon
            affine: 是否使用可学习仿射参数（TTA场景下通常设为False）
        """
        super().__init__(base_model)
        self.revin = RevIN(num_features, eps=eps, affine=affine)

    def forward(self, x):
        """
        x: [B, L, D]
        return: [B, H, D]
        """
        # Step 1: 实例归一化 - 去除当前批次的统计特征
        x_norm = self.revin(x, mode='norm')

        # Step 2: 模型预测
        with torch.no_grad():
            pred_norm = self.base_model(x_norm)

        # Step 3: 反归一化 - 恢复到原始尺度
        pred = self.revin(pred_norm, mode='denorm')

        return pred

    @property
    def name(self):
        return "RevIN"
