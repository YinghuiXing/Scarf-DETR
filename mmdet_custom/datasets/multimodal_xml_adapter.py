# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
import xml.etree.ElementTree as ET
from typing import List, Optional, Union

import copy
import mmcv
from mmengine.fileio import get, get_local_path, list_from_file
from mmdet.registry import DATASETS
from mmdet.datasets import BaseDetDataset


@DATASETS.register_module()
class Multimodal_XMLAdapter(BaseDetDataset):
    """XML dataset for LLVIP detection.

    Args:
        img_subdir (str): Subdir where images are stored. Default: JPEGImages.
        ann_subdir (str): Subdir where annotations are. Default: Annotations.
        backend_args (dict, optional): Arguments to instantiate the
            corresponding backend. Defaults to None.
    """

    def __init__(self,
                 img_suffix : str = '.jpg',
                 ann_subdir: str = 'Annotations',
                 custom_dict : dict = dict() , 
                 **kwargs) -> None:
        
        # 参数初始化
        self.img_suffix = img_suffix
        self.custom_dict = copy.copy(custom_dict)
        if custom_dict is not None :
            # 拿到自定义字典的第一件事就是先看当前是什么模态的数据集
            modal = self.custom_dict.get('modal' , 'full')  # 默认是多模态
            if modal  not in ["full" , "visible" , "infrared"]:  # 模态字段仅支持三个
                raise TypeError("Wrong modal, for LLVIP dataset, you can only set modal as 'full','visible' or 'infrared'")
            self.modal_type = modal
            self.specified_dataset_structure = self.custom_dict.get('specified_dataset_structure' , True)
            if self.specified_dataset_structure : # 遵循了指定结构
                img_dir_name = self.custom_dict.get('img_dir_name' , None)     
                if  self.modal_type == 'full':
                    # 如果是双模态的话，那么img_subdir作废，这时启用两个字段分别对应visible和infrared的路径
                    self.img_subdir = None
                    self.visible_img_sub_dir = "visible/" + img_dir_name 
                    self.infrared_img_sub_dir = "infrared/" + img_dir_name
                else :
                    # 单模态构建路径    
                    self.img_subdir = self.modal_type + "/" + img_dir_name  # eg. infrared/train
            else : # 没有遵循指定结构
                self.img_subdir = None
                if  self.modal_type == 'full':
                    # 如果是双模态的话，那么img_subdir作废，这时启用两个字段分别对应visible和infrared的路径
                    self.visible_img_abs_dir = self.custom_dict.get('visible_img_abs_path')
                    self.infrared_img_abs_dir = self.custom_dict.get('infrared_img_abs_path')
                elif self.modal_type == 'visible' :
                    self.img_subdir = self.custom_dict.get('visible_img_abs_path')
                elif self.modal_type == 'infrared' :
                    self.img_subdir = self.custom_dict.get('infrared_img_abs_path')
        self.ann_subdir = ann_subdir
        super().__init__(**kwargs)

    @property
    def sub_data_root(self) -> str:
        """Return the sub data root."""
        return self.data_prefix.get('sub_data_root', '')

    def load_data_list(self) -> List[dict]:
        """Load annotation from XML style ann_file.

        Returns:
            list[dict]: Annotation info from XML file.
        """
        assert self._metainfo.get('classes', None) is not None, \
            '`classes` in `XMLDataset` can not be None.'
        self.cat2label = {
            cat: i
            for i, cat in enumerate(self._metainfo['classes'])
        }

        data_list = []

        # 如果是ann_file = train.txt，那么获取的id都是训练图片的id
        if not self.specified_dataset_structure :
            self.ann_file = self.custom_dict.get('txt_abs_path')  # 修改ann_file字段
            
        img_ids = list_from_file(self.ann_file, backend_args=self.backend_args)  
        
        if self.modal_type != 'full' :  # 单模态数据集的构建
            for img_id in img_ids:
                file_name , xml_path = None, None
                if self.custom_dict['specified_dataset_structure'] :  # 指定LLVIP结构
                    file_name = osp.join(self.img_subdir, f'{img_id}%s' % self.img_suffix)
                    xml_path = osp.join(self.data_root,
                                        self.ann_subdir,     
                                        f'{img_id}.xml')
                else :  # 不指定结构，直接提供绝对路径
                    file_name = osp.join(self.img_subdir, f'{img_id}%s' % self.img_suffix)
                    xml_path = osp.join(self.custom_dict['ann_abs_path'],
                                        f'{img_id}.xml')

                raw_img_info = {}
                raw_img_info['img_id'] = img_id
                raw_img_info['file_name'] = file_name
                raw_img_info['xml_path'] = xml_path
                parsed_data_info = self.parse_data_info(raw_img_info)
                data_list.append(parsed_data_info)
        elif self.modal_type == 'full' :  # 当以图片对出现的时候，file_name不再有用
            for img_id in img_ids:
                visible_img_path = None
                infrared_img_path = None
                xml_path = None
                if self.custom_dict['specified_dataset_structure'] :
                    visible_img_path = osp.join(self.visible_img_sub_dir, f'{img_id}%s' % self.img_suffix)
                    infrared_img_path = osp.join(self.infrared_img_sub_dir , f'{img_id}%s' % self.img_suffix)
                    xml_path = osp.join(self.data_root,
                                        self.ann_subdir,     
                                        f'{img_id}.xml')
                else :
                    visible_img_path = osp.join(self.visible_img_abs_dir, f'{img_id}%s' % self.img_suffix)
                    infrared_img_path = osp.join(self.infrared_img_abs_dir, f'{img_id}%s' % self.img_suffix)
                    xml_path = osp.join(self.custom_dict['ann_abs_path'],
                                        f'{img_id}.xml')

                raw_img_info = {}
                raw_img_info['img_id'] = img_id
                raw_img_info['visible_img_path'] = visible_img_path
                raw_img_info['infrared_img_path'] = infrared_img_path
                raw_img_info['xml_path'] = xml_path
                parsed_data_info = self.parse_data_info(raw_img_info)
                data_list.append(parsed_data_info)
        else :
            raise Exception("Wrong modal_type")
        return data_list

    @property
    def bbox_min_size(self) -> Optional[int]:
        """Return the minimum size of bounding boxes in the images."""
        if self.filter_cfg is not None:
            return self.filter_cfg.get('bbox_min_size', None)
        else:
            return None

    def parse_data_info(self, img_info: dict) -> Union[dict, List[dict]]:
        """Parse raw annotation to target format.

        Args:
            img_info (dict): Raw image information, usually it includes
                `img_id`, `file_name`, and `xml_path`.

        Returns:
            Union[dict, List[dict]]: Parsed annotation.
        """
        data_info = {}
        if self.modal_type == 'full' :
            visible_img_path = osp.join(self.sub_data_root , img_info['visible_img_path'])
            infrared_img_path = osp.join(self.sub_data_root , img_info['infrared_img_path'])
            data_info['visible_img_path'] = visible_img_path
            data_info['infrared_img_path'] = infrared_img_path
        else :
            img_path = osp.join(self.sub_data_root, img_info['file_name'])
            data_info['img_path'] = img_path
        data_info['img_id'] = img_info['img_id']
        data_info['xml_path'] = img_info['xml_path']

        # deal with xml file
        with get_local_path(
                img_info['xml_path'],
                backend_args=self.backend_args) as local_path:
            raw_ann_info = ET.parse(local_path)
        root = raw_ann_info.getroot()
        size = root.find('size')
        if size is not None:
            width = int(size.find('width').text)
            height = int(size.find('height').text)
        else:
            img_bytes = get(img_path, backend_args=self.backend_args)
            img = mmcv.imfrombytes(img_bytes, backend='cv2')
            height, width = img.shape[:2]
            del img, img_bytes

        data_info['height'] = height
        data_info['width'] = width

        data_info['instances'] = self._parse_instance_info(
            raw_ann_info, minus_one=True)

        return data_info

    def _parse_instance_info(self,
                             raw_ann_info: ET,
                             minus_one: bool = True) -> List[dict]:
        """parse instance information.

        Args:
            raw_ann_info (ElementTree): ElementTree object.
            minus_one (bool): Whether to subtract 1 from the coordinates.
                Defaults to True.

        Returns:
            List[dict]: List of instances.
        """
        instances = []
        for obj in raw_ann_info.findall('object'):
            instance = {}
            name = obj.find('name').text
            if name not in self._metainfo['classes']:
                continue
            difficult = obj.find('difficult')
            difficult = 0 if difficult is None else int(difficult.text)
            bnd_box = obj.find('bndbox')
            bbox = [
                int(float(bnd_box.find('xmin').text)),
                int(float(bnd_box.find('ymin').text)),
                int(float(bnd_box.find('xmax').text)),
                int(float(bnd_box.find('ymax').text))
            ]

            # VOC needs to subtract 1 from the coordinates
            if minus_one:
                bbox = [x - 1 for x in bbox]

            ignore = False
            if self.bbox_min_size is not None:
                assert not self.test_mode
                w = bbox[2] - bbox[0]
                h = bbox[3] - bbox[1]
                if w < self.bbox_min_size or h < self.bbox_min_size:
                    ignore = True
            if difficult or ignore:
                instance['ignore_flag'] = 1
            else:
                instance['ignore_flag'] = 0
            instance['bbox'] = bbox
            instance['bbox_label'] = self.cat2label[name]
            instances.append(instance)
        return instances

    def filter_data(self) -> List[dict]:
        """Filter annotations according to filter_cfg.

        Returns:
            List[dict]: Filtered results.
        """
        if self.test_mode:
            return self.data_list

        filter_empty_gt = self.filter_cfg.get('filter_empty_gt', False) \
            if self.filter_cfg is not None else False
        min_size = self.filter_cfg.get('min_size', 0) \
            if self.filter_cfg is not None else 0

        valid_data_infos = []
        for i, data_info in enumerate(self.data_list):
            width = data_info['width']
            height = data_info['height']
            if filter_empty_gt and len(data_info['instances']) == 0:
                continue
            if min(width, height) >= min_size:
                valid_data_infos.append(data_info)

        return valid_data_infos




