# Copyright (c) OpenMMLab. All rights reserved.

from mmdet.registry import DATASETS
from .multimodal_coco import Multimodal_CocoDataset
from mmdet.datasets.api_wrappers import COCO

@DATASETS.register_module()
class GAIIC_COCO(Multimodal_CocoDataset):
    """Dataset for GAIIC."""

    METAINFO = {
        'classes':
        ("car","truck","bus","van","freight_car"),
        # palette is a list of color tuples, which is used for visualization.
        'palette': [(255, 0, 255),(100,100,100),(255,0,0),(0,255,0),(0,0,255)]
    }
    COCOAPI = COCO
    # ann_id is unique in coco dataset.
    ANN_ID_UNIQUE = True

