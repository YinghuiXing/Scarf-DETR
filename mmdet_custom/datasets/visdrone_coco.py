# Copyright (c) OpenMMLab. All rights reserved.

from mmdet.registry import DATASETS
from .multimodal_coco import Multimodal_CocoDataset
from mmdet.datasets.api_wrappers import COCO

@DATASETS.register_module()
class VisDrone_COCO(Multimodal_CocoDataset):
    """Dataset for VisDrone."""

    METAINFO = {
        'classes': ('ignored regions', 
                    'pedestrian', 
                    'people', 
                    'bicycle', 
                    'car', 
                    'van' , 
                    'truck' ,
                    'tricycle' ,
                    'awning-tricycle' , 
                    'bus' , 
                    'motor' ,
                    'others'),
        'palette': [
            (220, 20, 60), 
            (255, 77, 255), 
            (0, 0, 142),
            (0, 0, 230),
            (106, 0, 228), 
            (0, 60, 100),
            (127, 167, 115), 
            (59, 105, 106), 
            (142, 108, 45),
            (196, 172, 0), 
            (95, 54, 80), 
            (128, 76, 255)],
    }
    COCOAPI = COCO
    # ann_id is unique in coco dataset.
    ANN_ID_UNIQUE = True

