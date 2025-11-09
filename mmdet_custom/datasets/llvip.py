# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
from mmdet.registry import DATASETS
from .multimodal_xml_adapter import Multimodal_XMLAdapter

@DATASETS.register_module()
class LLVIP(Multimodal_XMLAdapter):
    """Dataset for PASCAL VOC."""

    METAINFO = {
        'classes':
        ('person',),
        # palette is a list of color tuples, which is used for visualization.
        'palette': [(106, 0, 228)]
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
     
