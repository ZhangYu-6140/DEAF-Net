# Copyright (c) OpenMMLab. All rights reserved.
from .dior import DIORDataset  # noqa: F401, F403
from .dota import DOTAv2Dataset  # noqa: F401, F403
from .dota import DOTADataset, DOTAv15Dataset
from .hrsc import HRSCDataset  # noqa: F401, F403
from .dronevehicle import DVDataset,SingleDVDataset  # noqa: F401, F403
from .transforms import *  # noqa: F401, F403
from .RGBTPerson import PersonDataset,SinglePersonDataset
from .vedai import VEDAI,SingleVEDAI

__all__ = ["DOTADataset", "DOTAv15Dataset", "DOTAv2Dataset", "HRSCDataset", "DIORDataset", "DVDataset","SingleDVDataset","PersonDataset","SinglePersonDataset","VEDAI","SingleVEDAI"]
