
# # Copyright (c) Yangshuo.
import random
import warnings
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data._utils.collate import \
    default_collate as torch_default_collate

from mmengine.registry import FUNCTIONS
from mmengine.structures import BaseDataElement
import re

# 定义 np_str_obj_array_pattern
np_str_obj_array_pattern = re.compile(r'[SaUO]')

from mmengine.dataset.utils import default_collate , pseudo_collate

# FUNCTIONS is new in MMEngine v0.7.0. Reserve the `COLLATE_FUNCTIONS` to keep
# the compatibility.
COLLATE_FUNCTIONS = FUNCTIONS


def convert_to_three_channels(img):
    """Convert a 6-channel image to 3-channel by randomly selecting 
    either the first 3 channels or the last 3 channels."""
    assert img.shape[0] == 6, "Input image must have 6 channels"
    if np.random.rand() > 0.5:
        return img[:3, :, :]  # 前3个通道
    else:
        return img[3:, :, :]  # 后3个通道


@FUNCTIONS.register_module()
def modality_dropout_collate(data_batch: Sequence) -> Any:
    """Convert list of data sampled from dataset into a batch of data, of which
    type consistent with the type of each data_itement in ``data_batch``.

    Different from :func:`pseudo_collate`, ``default_collate`` will stack
    tensor contained in ``data_batch`` into a batched tensor with the
    first dimension batch size, and then move input tensor to the target
    device.

    Different from ``default_collate`` in pytorch, ``default_collate`` will
    not process ``BaseDataElement``.

    This code is referenced from:
    `Pytorch default_collate <https://github.com/pytorch/pytorch/blob/master/torch/utils/data/_utils/collate.py>`_.

    Note:
        ``default_collate`` only accept input tensor with the same shape.

    Args:
        data_batch (Sequence): Data sampled from dataset.

    Returns:
        Any: Data in the same format as the data_itement of ``data_batch``, of which
        tensors have been stacked, and ndarray, int, float have been
        converted to tensors.
    """  # noqa: E501
    data_item = data_batch[0]
    data_item_type = type(data_item)
    # Check if any item in the batch has 3 channels
    if len(data_batch) > 1 :
        status = [item['data_samples'].modality_flag for item in data_batch]
        all_six_channels = all(status)
        if not all_six_channels:
            # Convert all items to 3 channels if any item has 3 channels
            for i , st in enumerate(status):
                if st : 
                    data_batch[i]['inputs'] = convert_to_three_channels(data_batch[i]['inputs'])
    if isinstance(data_item, (str, bytes)):
        return data_batch
    elif isinstance(data_item, tuple) and hasattr(data_item, '_fields'):
        # named tuple
        return data_item_type(*(pseudo_collate(samples)
                                for samples in zip(*data_batch)))
    elif isinstance(data_item, Sequence):
        # check to make sure that the data_itements in batch have
        # consistent size
        it = iter(data_batch)
        data_item_size = len(next(it))
        if not all(len(data_item) == data_item_size for data_item in it):
            raise RuntimeError(
                'each data_itement in list of batch should be of equal size')
        transposed = list(zip(*data_batch))

        if isinstance(data_item, tuple):
            return [pseudo_collate(samples)
                    for samples in transposed]  # Compat with Pytorch.
        else:
            try:
                return data_item_type(
                    [pseudo_collate(samples) for samples in transposed])
            except TypeError:
                # The sequence type may not support `__init__(iterable)`
                # (e.g., `range`).
                return [pseudo_collate(samples) for samples in transposed]
    elif isinstance(data_item, Mapping):
        return data_item_type({
            key: pseudo_collate([d[key] for d in data_batch])
            for key in data_item
        })
    else:
        return data_batch



@FUNCTIONS.register_module()
def modality_dropout_collate2(data_batch: Sequence) -> Any:
    """Convert list of data sampled from dataset into a batch of data, of which
    type consistent with the type of each data_itement in ``data_batch``.

    Different from :func:`pseudo_collate`, ``default_collate`` will stack
    tensor contained in ``data_batch`` into a batched tensor with the
    first dimension batch size, and then move input tensor to the target
    device.

    Different from ``default_collate`` in pytorch, ``default_collate`` will
    not process ``BaseDataElement``.

    This code is referenced from:
    `Pytorch default_collate <https://github.com/pytorch/pytorch/blob/master/torch/utils/data/_utils/collate.py>`_.

    Note:
        ``default_collate`` only accept input tensor with the same shape.

    Args:
        data_batch (Sequence): Data sampled from dataset.

    Returns:
        Any: Data in the same format as the data_itement of ``data_batch``, of which
        tensors have been stacked, and ndarray, int, float have been
        converted to tensors.
    """  # noqa: E501

    data_item = data_batch[0]
    data_item_type = type(data_item)

    # if len(data_batch) > 1 :
    status = [item['data_samples'].modality_flag for item in data_batch]
    keep = all(status)
    # 如果keep是True 那么整个batch将会堆叠成bs,6,h,w  其中hw是当前batch的最大hw  我们不需要任何其他改动
    # 如果keep是False 那么我们将手动修改data_batch  将该列表扩充成两倍
    if not keep:
        # 遍历每一个元素 每一个元素一共两个字段  inputs和data_samples
        vis = []
        tir = []
        for i , data in enumerate(data_batch):    
            vis_img , tir_img = data['inputs'][:3,:,:] , data['inputs'][3:,:,:]
            vis_data = dict(
                inputs = vis_img ,
                data_samples=data['data_samples'] , 
            ) 
            tir_data = dict(
                inputs = tir_img ,
                data_samples=data['data_samples'] , 
            ) 
            vis.append(vis_data)
            tir.append(tir_data)
        vis.extend(tir)
        data_batch = vis 
        # if random.random() < 0.5 : 
        #     vis.extend(tir)
        #     data_batch = vis 
        # else :
        #     tir.extend(vis)
        #     data_batch = tir

    
    
    if isinstance(data_item, (str, bytes)):
        return data_batch
    elif isinstance(data_item, tuple) and hasattr(data_item, '_fields'):
        # named tuple
        return data_item_type(*(pseudo_collate(samples)
                                for samples in zip(*data_batch)))
    elif isinstance(data_item, Sequence):
        # check to make sure that the data_itements in batch have
        # consistent size
        it = iter(data_batch)
        data_item_size = len(next(it))
        if not all(len(data_item) == data_item_size for data_item in it):
            raise RuntimeError(
                'each data_itement in list of batch should be of equal size')
        transposed = list(zip(*data_batch))

        if isinstance(data_item, tuple):
            return [pseudo_collate(samples)
                    for samples in transposed]  # Compat with Pytorch.
        else:
            try:
                return data_item_type(
                    [pseudo_collate(samples) for samples in transposed])
            except TypeError:
                # The sequence type may not support `__init__(iterable)`
                # (e.g., `range`).
                return [pseudo_collate(samples) for samples in transposed]
    elif isinstance(data_item, Mapping):
        return data_item_type({
            key: pseudo_collate([d[key] for d in data_batch])
            for key in data_item
        })
    else:
        return data_batch








# @FUNCTIONS.register_module()
# def modality_dropout_collate(data_batch: Sequence) -> Any:
#     """Convert list of data sampled from dataset into a batch of data, of which
#     type consistent with the type of each data_itement in ``data_batch``.

#     Different from :func:`pseudo_collate`, ``default_collate`` will stack
#     tensor contained in ``data_batch`` into a batched tensor with the
#     first dimension batch size, and then move input tensor to the target
#     device.

#     Different from ``default_collate`` in pytorch, ``default_collate`` will
#     not process ``BaseDataElement``.

#     This code is referenced from:
#     `Pytorch default_collate <https://github.com/pytorch/pytorch/blob/master/torch/utils/data/_utils/collate.py>`_.

#     Note:
#         ``default_collate`` only accept input tensor with the same shape.

#     Args:
#         data_batch (Sequence): Data sampled from dataset.

#     Returns:
#         Any: Data in the same format as the data_itement of ``data_batch``, of which
#         tensors have been stacked, and ndarray, int, float have been
#         converted to tensors.
#     """  # noqa: E501
#     data_item = data_batch[0]
#     data_item_type = type(data_item)
#     # Check if any item in the batch has 3 channels
#     if len(data_batch) > 1 :
#         status = [item['data_samples'].modality_flag for item in data_batch]
#         all_six_channels = all(status)
#         if not all_six_channels:
#             # Convert all items to 3 channels if any item has 3 channels
#             for i , st in enumerate(status):
#                 if st : 
#                     data_batch[i]['inputs'] = convert_to_three_channels(data_batch[i]['inputs'])
           
    
#     if isinstance(data_item, (BaseDataElement, str, bytes)):
#         return data_batch
#     elif isinstance(data_item, tuple) and hasattr(data_item, '_fields'):
#         # named tuple
#         return data_item_type(*(default_collate(samples)
#                                 for samples in zip(*data_batch)))
#     elif isinstance(data_item, Sequence):
#         # check to make sure that the data_itements in batch have
#         # consistent size
#         it = iter(data_batch)
#         data_item_size = len(next(it))
#         if not all(len(data_item) == data_item_size for data_item in it):
#             raise RuntimeError(
#                 'each data_itement in list of batch should be of equal size')
#         transposed = list(zip(*data_batch))

#         if isinstance(data_item, tuple):
#             return [default_collate(samples)
#                     for samples in transposed]  # Compat with Pytorch.
#         else:
#             try:
#                 return data_item_type(
#                     [default_collate(samples) for samples in transposed])
#             except TypeError:
#                 # The sequence type may not support `__init__(iterable)`
#                 # (e.g., `range`).
#                 return [default_collate(samples) for samples in transposed]
#     elif isinstance(data_item, Mapping):
#         return data_item_type({
#             key: default_collate([d[key] for d in data_batch])
#             for key in data_item
#         })
#     else:
#         return torch_default_collate(data_batch)


# @FUNCTIONS.register_module()
# def silver_bullet(data_batch: Sequence) -> Any:
#     """Convert list of data sampled from dataset into a batch of data, of which
#     type consistent with the type of each data_itement in ``data_batch``.

#     Different from :func:`pseudo_collate`, ``default_collate`` will stack
#     tensor contained in ``data_batch`` into a batched tensor with the
#     first dimension batch size, and then move input tensor to the target
#     device.

#     Different from ``default_collate`` in pytorch, ``default_collate`` will
#     not process ``BaseDataElement``.

#     This code is referenced from:
#     `Pytorch default_collate <https://github.com/pytorch/pytorch/blob/master/torch/utils/data/_utils/collate.py>`_.

#     Note:
#         ``default_collate`` only accept input tensor with the same shape.

#     Args:
#         data_batch (Sequence): Data sampled from dataset.

#     Returns:
#         Any: Data in the same format as the data_itement of ``data_batch``, of which
#         tensors have been stacked, and ndarray, int, float have been
#         converted to tensors.
#     """  # noqa: E501

#     data_item = data_batch[0]
#     data_item_type = type(data_item)

#     if isinstance(data_item, (BaseDataElement, str, bytes)):
#         return data_batch
#     elif isinstance(data_item, tuple) and hasattr(data_item, '_fields'):
#         # named_tuple
#         return data_item_type(*(default_collate(samples)
#                                 for samples in zip(*data_batch)))
#     elif isinstance(data_item, Sequence):
#         # check to make sure that the data_itements in batch have
#         # consistent size
#         it = iter(data_batch)
#         data_item_size = len(next(it))
#         if not all(len(data_item) == data_item_size for data_item in it):
#             raise RuntimeError(
#                 'each data_itement in list of batch should be of equal size')
#         transposed = list(zip(*data_batch))

#         if isinstance(data_item, tuple):
#             return [default_collate(samples)
#                     for samples in transposed]  # Compat with Pytorch.
#         else:
#             try:
#                 return data_item_type(
#                     [default_collate(samples) for samples in transposed])
#             except TypeError:
#                 # The sequence type may not support `__init__(iterable)`
#                 # (e.g., `range`).
#                 return [default_collate(samples) for samples in transposed]
#     elif isinstance(data_item, Mapping):
#         return data_item_type({
#             key: default_collate([d[key] for d in data_batch])
#             for key in data_item
#         })
#     else:
#         return torch.stack([item for item in data_batch], 0)
#         # return torch_default_collate(data_batch)


########
# # 以下代码仍在加工中
# def resize_image(img, size):
#     return torch.nn.functional.interpolate(img.unsqueeze(0), size=size, mode='bilinear', align_corners=False).squeeze(0)
# # 自定义collate函数
# @FUNCTIONS.register_module()
# def modality_dropout_collate(data_batch: Sequence) -> Any:
#     """Convert list of data sampled from dataset into a batch of data, of which
#     type consistent with the type of each data_item in ``data_batch``.

#     Args:
#         data_batch (Sequence): Data sampled from dataset.

#     Returns:
#         Any: Data in the same format as the data_item of ``data_batch``, of which
#         tensors have been stacked, and ndarray, int, float have been
#         converted to tensors.
#     """
#     data_item = data_batch[0]
#     data_item_type = type(data_item)
#     # Check if any item in the batch has 3 channels
#     if len(data_batch) > 1 :
#         status = [item['data_samples'].modality_flag for item in data_batch]
#         all_six_channels = all(status)
#         if not all_six_channels:
#             # Convert all items to 3 channels if any item has 3 channels
#             for i , st in enumerate(status):
#                 if st : 
#                     data_batch[i]['inputs'] = convert_to_three_channels(data_batch[i]['inputs'])
#     # 获取所有图像的最大尺寸
#     max_height = max(item['inputs'].shape[1] for item in data_batch)
#     max_width = max(item['inputs'].shape[2] for item in data_batch)

#     # 调整图像尺寸以匹配最大尺寸
#     for item in data_batch:
#         item['inputs'] = resize_image(item['inputs'], size=(max_height, max_width))
#     return default_collate(data_batch)

# def default_collate(batch):
#     """Puts each data field into a tensor with outer dimension batch size."""
#     elem = batch[0]
#     elem_type = type(elem)

#     if isinstance(elem, (BaseDataElement, str, bytes)):
#         return batch
#     elif isinstance(elem, torch.Tensor):
#         out = None
#         if torch.utils.data.get_worker_info() is not None:
#             # If we're in a background process, concatenate directly into a
#             # shared memory tensor to avoid an extra copy
#             numel = sum([x.numel() for x in batch])
#             storage = elem.storage()._new_shared(numel)
#             out = elem.new(storage)
#         return torch.stack(batch, 0, out=out)
#     elif elem_type.__module__ == 'numpy' and elem_type.__name__ != 'str_' and elem_type.__name__ != 'string_':
#         if elem_type.__name__ in {'ndarray', 'memmap'}:
#             # array of string classes and object
#             if np_str_obj_array_pattern.search(elem.dtype.str) is not None:
#                 raise TypeError(f'batch must contain tensors, numpy arrays, numbers, dicts or lists; found {elem.dtype}')
#             return torch.stack([torch.as_tensor(b) for b in batch], 0)
#         elif elem.shape == ():  # scalars
#             return torch.as_tensor(batch)
#     elif isinstance(elem, float):
#         return torch.tensor(batch, dtype=torch.float64)
#     elif isinstance(elem, int):
#         return torch.tensor(batch)
#     elif isinstance(elem, str):
#         return batch
#     elif isinstance(elem, Mapping):
#         return {key: default_collate([d[key] for d in batch]) for key in elem}
#     elif isinstance(elem, Sequence):
#         # check to make sure that the elements in batch have consistent size
#         it = iter(batch)
#         elem_size = len(next(it))
#         if not all(len(elem) == elem_size for elem in it):
#             raise RuntimeError('each element in list of batch should be of equal size')
#         transposed = zip(*batch)
#         return [default_collate(samples) for samples in transposed]
#     raise TypeError(f'batch must contain tensors, numpy arrays, numbers, dicts or lists; found {elem_type}')