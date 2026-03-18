"""TTA方法基类"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod


class BaseTTA(ABC, nn.Module):
    """
    Test-Time Adaptation 基类
    所有TTA方法继承此类，包装一个预训练的base_model
    """

    def __init__(self, base_model, **kwargs):
        super().__init__()
        self.base_model = base_model
        # 冻结base_model参数
        for p in self.base_model.parameters():
            p.requires_grad = False

    @abstractmethod
    def forward(self, x):
        """
        x: [B, L, D] 输入时序
        return: [B, H, D] 预测输出
        """
        pass

    def adapt(self, x):
        """
        在线自适应步骤（RevIN不需要，后续TAFAS/DynaTTA会用到）
        默认不做任何操作
        """
        pass

    @property
    def name(self):
        return self.__class__.__name__
