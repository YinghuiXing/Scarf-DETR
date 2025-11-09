# Copyright (c) OpenMMLab. All rights reserved.

from mmdet.registry import DATASETS
from .multimodal_coco import Multimodal_CocoDataset
from mmdet.datasets.api_wrappers import COCO

@DATASETS.register_module()
class LLVIP_COCO(Multimodal_CocoDataset):
    """Dataset for M3FD."""

    METAINFO = {
        'classes': ('person',),
        'palette': [
            (220, 20, 60)],
    }
    COCOAPI = COCO
    # ann_id is unique in coco dataset.
    ANN_ID_UNIQUE = True

