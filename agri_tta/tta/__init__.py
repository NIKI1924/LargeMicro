"""
TTA (Test-Time Adaptation) 模块
用于缓解时序预测中的分布偏移问题
"""

from .base import BaseTTA
from .revin import RevIN, RevINWrapper
from .tafas import TAFAS, GatedCalibrationModule, detect_dominant_period
from .dynatta import DynaTTA, ShiftEstimator, DynamicScheduler
from .agri_tta import AgriTTABase, AgriTTALoss, PeriodAwareScheduler
