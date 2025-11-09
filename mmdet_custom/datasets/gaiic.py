# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
from mmdet.registry import DATASETS
from .multimodal_xml_adapter import Multimodal_XMLAdapter

@DATASETS.register_module()
class GAIIC(Multimodal_XMLAdapter):
    """Dataset for PASCAL VOC."""

    METAINFO = {
        'classes':
        ("car","truck","bus","van","freight_car"),
        # palette is a list of color tuples, which is used for visualization.
        'palette': [(255, 0, 255),(100,100,100),(255,0,0),(0,255,0),(0,0,255)]
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
