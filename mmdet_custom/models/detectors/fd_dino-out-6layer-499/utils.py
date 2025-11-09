# Copyright (c) OpenMMLab. All rights reserved.
import math
import warnings
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from mmcv.cnn import (Linear, build_activation_layer, build_conv_layer,
                      build_norm_layer)
from mmcv.cnn.bricks.drop import Dropout
from mmengine.model import BaseModule, ModuleList
from mmengine.utils import to_2tuple
from torch import Tensor, nn

from mmdet.registry import MODELS
from mmdet.utils import OptConfigType, OptMultiConfig


def nlc_to_nchw(x: Tensor, hw_shape: Sequence[int]) -> Tensor:
    """Convert [N, L, C] shape tensor to [N, C, H, W] shape tensor.

    Args:
        x (Tensor): The input tensor of shape [N, L, C] before conversion.
        hw_shape (Sequence[int]): The height and width of output feature map.

    Returns:
        Tensor: The output tensor of shape [N, C, H, W] after conversion.
    """
    H, W = hw_shape
    assert len(x.shape) == 3
    B, L, C = x.shape
    assert L == H * W, 'The seq_len does not match H, W'
    return x.transpose(1, 2).reshape(B, C, H, W).contiguous()


def nchw_to_nlc(x):
    """Flatten [N, C, H, W] shape tensor to [N, L, C] shape tensor.

    Args:
        x (Tensor): The input tensor of shape [N, C, H, W] before conversion.

    Returns:
        Tensor: The output tensor of shape [N, L, C] after conversion.
    """
    assert len(x.shape) == 4
    return x.flatten(2).transpose(1, 2).contiguous()


def coordinate_to_encoding(coord_tensor: Tensor,
                           num_feats: int = 128,
                           temperature: int = 10000,
                           scale: float = 2 * math.pi):
    """Convert coordinate tensor to positional encoding.

    Args:
        coord_tensor (Tensor): Coordinate tensor to be converted to
            positional encoding. With the last dimension as 2 or 4.
        num_feats (int, optional): The feature dimension for each position
            along x-axis or y-axis. Note the final returned dimension
            for each position is 2 times of this value. Defaults to 128.
        temperature (int, optional): The temperature used for scaling
            the position embedding. Defaults to 10000.
        scale (float, optional): A scale factor that scales the position
            embedding. The scale will be used only when `normalize` is True.
            Defaults to 2*pi.
    Returns:
        Tensor: Returned encoded positional tensor.
    """
    dim_t = torch.arange(
        num_feats, dtype=torch.float32, device=coord_tensor.device)
    dim_t = temperature**(2 * (dim_t // 2) / num_feats)
    x_embed = coord_tensor[..., 0] * scale
    y_embed = coord_tensor[..., 1] * scale
    pos_x = x_embed[..., None] / dim_t
    pos_y = y_embed[..., None] / dim_t
    pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()),
                        dim=-1).flatten(2)
    pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()),
                        dim=-1).flatten(2)
    if coord_tensor.size(-1) == 2:
        pos = torch.cat((pos_y, pos_x), dim=-1)
    elif coord_tensor.size(-1) == 4:
        w_embed = coord_tensor[..., 2] * scale
        pos_w = w_embed[..., None] / dim_t
        pos_w = torch.stack((pos_w[..., 0::2].sin(), pos_w[..., 1::2].cos()),
                            dim=-1).flatten(2)

        h_embed = coord_tensor[..., 3] * scale
        pos_h = h_embed[..., None] / dim_t
        pos_h = torch.stack((pos_h[..., 0::2].sin(), pos_h[..., 1::2].cos()),
                            dim=-1).flatten(2)

        pos = torch.cat((pos_y, pos_x, pos_w, pos_h), dim=-1)
    else:
        raise ValueError('Unknown pos_tensor shape(-1):{}'.format(
            coord_tensor.size(-1)))
    return pos


def inverse_sigmoid(x: Tensor, eps: float = 1e-5) -> Tensor:
    """Inverse function of sigmoid.

    Args:
        x (Tensor): The tensor to do the inverse.
        eps (float): EPS avoid numerical overflow. Defaults 1e-5.
    Returns:
        Tensor: The x has passed the inverse function of sigmoid, has the same
        shape with input.
    """
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


class MLP(BaseModule):
    """Very simple multi-layer perceptron (also called FFN) with relu. Mostly
    used in DETR series detectors.

    Args:
        input_dim (int): Feature dim of the input tensor.
        hidden_dim (int): Feature dim of the hidden layer.
        output_dim (int): Feature dim of the output tensor.
        num_layers (int): Number of FFN layers. As the last
            layer of MLP only contains FFN (Linear).
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 num_layers: int) -> None:
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = ModuleList(
            Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x: Tensor) -> Tensor:
        """Forward function of MLP.

        Args:
            x (Tensor): The input feature, has shape
                (num_queries, bs, input_dim).
        Returns:
            Tensor: The output feature, has shape
                (num_queries, bs, output_dim).
        """
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x



def split_batch_dict_by_modality(data_dict, batch_size: int, num_modalities: int = 3):
    """
    将字典中的所有 Tensor (张量) 沿批次维度 (dim 0 或 dim 1) 
    根据实际的 batch_size 和模态数量进行分离。

    假设批次堆叠顺序为: [Modality_1 * BS, Modality_2 * BS, ..., Modality_N * BS]

    Args:
        data_dict (Dict): 包含 Tensor 或 Tensor 列表的输入字典。
        batch_size (int): 单个模态的真实批次大小 (BS)。
        num_modalities (int): 模态数量 (这里是 3: vis, ir, fusion)。

    Returns:
        List[Dict]: 包含 num_modalities 个子字典的列表，顺序对应堆叠顺序。
    """
    
    split_dicts = [{} for _ in range(num_modalities)]
    total_batch_size = batch_size * num_modalities # 3 * BS
    
    for key, value in data_dict.items():
        if isinstance(value, torch.Tensor):
            # 1. 处理普通 Tensor (例如 enc_outputs_class, enc_outputs_coord)
            
            split_dim = -1
            
            # 确定分割维度: 
            # 1) 尝试 dim 0: 检查是否等于 3 * BS
            if value.shape[0] == total_batch_size:
                split_dim = 0
            # 2) 尝试 dim 1: 检查是否等于 3 * BS (例如 hidden_states [6, 3*BS, ...])
            elif value.shape[1] == total_batch_size:
                split_dim = 1
            
            if split_dim != -1:
                # 使用切片或 torch.split 进行分离
                # torch.split 需要一个包含每个块大小的列表
                split_sizes = [batch_size] * num_modalities
                splits = torch.split(value, split_sizes, dim=split_dim)

                for i in range(num_modalities):
                    split_dicts[i][key] = splits[i]
            else:
                # 如果张量的批次维度不匹配 (不是 3*BS)，则不分割，复制给每个子字典
                print(f"Warning: Tensor '{key}' has shape {value.shape}. Expected {total_batch_size} in dim 0 or 1. Skipping split and replicating.")
                for i in range(num_modalities):
                     split_dicts[i][key] = value.clone()
                     
        elif isinstance(value, list):
            # 2. 处理 Tensor 列表 (例如 references)
            for i in range(num_modalities):
                split_dicts[i][key] = [] # 初始化子列表
                
            for tensor in value:
                # 假设列表中的每个 Tensor 的批次维度也在 dim 0 或 dim 1
                split_dim = -1
                if tensor.shape[0] == total_batch_size:
                    split_dim = 0
                elif tensor.shape[1] == total_batch_size:
                    split_dim = 1
                    
                if split_dim != -1:
                    split_sizes = [batch_size] * num_modalities
                    splits = torch.split(tensor, split_sizes, dim=split_dim)
                    
                    for i in range(num_modalities):
                        split_dicts[i][key].append(splits[i])
                else:
                    # 如果列表中的 Tensor 结构不匹配，则不对其进行分割，复制给每个子字典
                     print(f"Warning: Tensor in list '{key}' has shape {tensor.shape}. Expected {total_batch_size} in dim 0 or 1. Replicating.")
                     for i in range(num_modalities):
                         split_dicts[i][key].append(tensor.clone())

        elif isinstance(value, dict):
            # 3. 处理字典 (例如 dn_meta) - 不分割，复制给每个子字典
            for i in range(num_modalities):
                split_dicts[i][key] = value.copy() 
                
        else:
            # 4. 处理其他类型 - 不分割，复制给每个子字典
            for i in range(num_modalities):
                split_dicts[i][key] = value
                
    return split_dicts