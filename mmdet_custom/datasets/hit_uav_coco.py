# Copyright (c) OpenMMLab. All rights reserved.

from mmdet.registry import DATASETS
from .multimodal_coco import Multimodal_CocoDataset
from mmdet.datasets.api_wrappers import COCO

@DATASETS.register_module()
class HIT_UAV_COCO(Multimodal_CocoDataset):
    """Dataset for M3FD."""

    METAINFO = {
        'classes': ('Person', 'Car', 'Bicycle', 'OtherVehicle', 'DontCare'),
        'palette': [
            (220, 20, 60), (255, 77, 255), (0, 0, 142), (0, 0, 230), (106, 0, 228)],
    }
    COCOAPI = COCO
    # ann_id is unique in coco dataset.
    ANN_ID_UNIQUE = True

