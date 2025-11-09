# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
import xml.etree.ElementTree as ET
from typing import List, Optional, Union

import mmcv
from mmdet.registry import DATASETS
from .multimodal_xml_adapter import Multimodal_XMLAdapter

@DATASETS.register_module()
class KAIST(Multimodal_XMLAdapter):
    """Dataset for PASCAL VOC."""

    METAINFO = {
        'classes':
        ('person',),
        # palette is a list of color tuples, which is used for visualization.
        'palette': [(106, 0, 228)]
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # print(self.test_mode)
        # print(kwargs)
        # exit()
        # lst = ['ann_file', 'ann_subdir', 'backend_args', 'bbox_min_size', \
        #     'caption_prompt', 'cat2label', 'data_address', 'data_bytes', \
        #     'data_list', 'data_prefix', 'data_root', 'filter_cfg', 'filter_data',\
        #     'full_init', 'get_cat_ids', 'get_data_info', 'get_subset', 'get_subset_', \
        #     'img_subdir', 'load_data_list', 'load_proposals', 'max_refetch', 'metainfo', \
        #     'parse_data_info', 'pipeline', 'prepare_data', 'proposal_file', 'return_classes', 'seg_map_suffix', 'serialize_data', 'sub_data_root', 'test_mode']
        
        # for k in lst :
        #     attr = getattr(self,k)
        #     print(f'{k}: {attr}')
        # exit()

