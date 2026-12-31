# Copyright (c) OpenMMLab. All rights reserved.
from .dota_metric import DOTAMetric
from .rotated_coco_metric import RotatedCocoMetric
from .person_metric import PersonMetric

__all__ = ['DOTAMetric', 'RotatedCocoMetric', 'PersonMetric']
