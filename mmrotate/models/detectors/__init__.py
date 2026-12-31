# Copyright (c) OpenMMLab. All rights reserved.
from .h2rbox import H2RBoxDetector
from .h2rbox_v2 import H2RBoxV2Detector
from .refine_single_stage import RefineSingleStageDetector
from .dmm_s2anet import virRefineSingleStageDetector
from .mydetector import MyDetector
from .baseline import BaselineDetector
from .DEAF import DEAFDetector

__all__ = [
    "RefineSingleStageDetector",
    "H2RBoxDetector",
    "H2RBoxV2Detector",
    "virRefineSingleStageDetector",
    "MyDetector",
    "BaselineDetector",
    "DEAFDetector",
]
