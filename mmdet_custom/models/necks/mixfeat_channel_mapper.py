# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Tuple, Union

import torch.nn as nn
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from torch import Tensor
import torch
from mmdet.registry import MODELS
from mmdet.utils import OptConfigType, OptMultiConfig
import numpy as np

@MODELS.register_module()
class RGBT_MixFeatChannelMapper(BaseModule):
    """Channel Mapper to reduce/increase channels of backbone features.

    This is used to reduce/increase channels of backbone features.

    Args:
        in_channels (List[int]): Number of input channels per scale.
        out_channels (int): Number of output channels (used at each scale).
        kernel_size (int, optional): kernel_size for reducing channels (used
            at each scale). Default: 3.
        conv_cfg (:obj:`ConfigDict` or dict, optional): Config dict for
            convolution layer. Default: None.
        norm_cfg (:obj:`ConfigDict` or dict, optional): Config dict for
            normalization layer. Default: None.
        act_cfg (:obj:`ConfigDict` or dict, optional): Config dict for
            activation layer in ConvModule. Default: dict(type='ReLU').
        bias (bool | str): If specified as `auto`, it will be decided by the
            norm_cfg. Bias will be set as True if `norm_cfg` is None, otherwise
            False. Default: "auto".
        num_outs (int, optional): Number of output feature maps. There would
            be extra_convs when num_outs larger than the length of in_channels.
        init_cfg (:obj:`ConfigDict` or dict or list[:obj:`ConfigDict` or dict],
            optional): Initialization config dict.
    Example:
        >>> import torch
        >>> in_channels = [2, 3, 5, 7]
        >>> scales = [340, 170, 84, 43]
        >>> inputs = [torch.rand(1, c, s, s)
        ...           for c, s in zip(in_channels, scales)]
        >>> self = ChannelMapper(in_channels, 11, 3).eval()
        >>> outputs = self.forward(inputs)
        >>> for i in range(len(outputs)):
        ...     print(f'outputs[{i}].shape = {outputs[i].shape}')
        outputs[0].shape = torch.Size([1, 11, 340, 340])
        outputs[1].shape = torch.Size([1, 11, 170, 170])
        outputs[2].shape = torch.Size([1, 11, 84, 84])
        outputs[3].shape = torch.Size([1, 11, 43, 43])
    """

    def __init__(
        self,
        in_channels: List[int],
        out_channels: int,
        kernel_size: int = 3,
        conv_cfg: OptConfigType = None,
        norm_cfg: OptConfigType = None,
        act_cfg: OptConfigType = dict(type='ReLU'),
        bias: Union[bool, str] = 'auto',
        num_outs: int = None,
        init_cfg: OptMultiConfig = dict(
            type='Xavier', layer='Conv2d', distribution='uniform')
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        assert isinstance(in_channels, list)
        self.extra_convs = None
        if num_outs is None:
            num_outs = len(in_channels)
        self.convs = nn.ModuleList()
        for in_channel in in_channels:
            self.convs.append(
                ConvModule(
                    in_channel,
                    out_channels,
                    kernel_size,
                    padding=(kernel_size - 1) // 2,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg,
                    bias=bias))
        if num_outs > len(in_channels):
            self.extra_convs = nn.ModuleList()
            for i in range(len(in_channels), num_outs):
                if i == len(in_channels):
                    in_channel = in_channels[-1]
                else:
                    in_channel = out_channels
                self.extra_convs.append(
                    ConvModule(
                        in_channel,
                        out_channels,
                        3,
                        stride=2,
                        padding=1,
                        conv_cfg=conv_cfg,
                        norm_cfg=norm_cfg,
                        act_cfg=act_cfg,
                        bias=bias))

    def forward(self, inputs: List[Tuple[Tensor]]) -> Tuple[Tensor]:   # 生成和rgb（t）一样大小的二值mask，然后进行相乘 在空间维度上进行拼接
        """Forward function."""
        assert len(inputs[0]) == len(self.convs)  # 这个断言无论对健全模态还是缺失模态都适用
        
        if len(inputs) == 2 :  # 说明传递过来的是[[rgb的四个阶段特征], [t的四个阶段特征]] 
            # 生成和单模态图像等大的3通道mask
            # 对每个阶段的特征进行混合
            blended_features = []
            for rgb_feature, t_feature in zip(inputs[0], inputs[1]):
                h , w = rgb_feature.shape[2:]
                mask = generate_checkerboard_mask(h,w)
                blended_feature = blend_features(rgb_feature, t_feature, mask)
                blended_features.append(blended_feature)
            # 使用convs进行特征愈合
            inputs = blended_features
        else : 
            inputs = inputs[0]
        
        outs = [self.convs[i](inputs[i]) for i in range(len(inputs))]
        if self.extra_convs:
            for i in range(len(self.extra_convs)):
                if i == 0:
                    outs.append(self.extra_convs[0](inputs[-1]))
                else:
                    outs.append(self.extra_convs[i](outs[-1]))
        return tuple(outs)         
                    
                    
                    
                    
    # def forward(self, inputs: List[Tuple[Tensor]]) -> Tuple[Tensor]:   # 生成和rgb（t）一样大小的二值mask，然后进行相乘 在空间维度上进行拼接
    #     """Forward function."""    
        # # inputs  [[tensor0,...,3],[tensor0,...,3]]
        # rgbs , ts = inputs[0] , inputs[1]  # rgbs [[bs,c,h0,w0],[bs,c,h1,w1],[bs,c,h2,w2],[bs,c,h3,w3]]
        # bs = rgbs[0].size(0)
        # outs = [self.convs[i](torch.cat([rgbs[i],ts[i]],dim=0)) for i in range(len(rgbs))]
        # if self.extra_convs:
        #     for i in range(len(self.extra_convs)):
        #         if i == 0:
        #             outs.append(self.extra_convs[0](torch.cat([rgbs[-1],ts[-1]],dim=0)))
        #         else:
        #             outs.append(self.extra_convs[i](outs[-1]))
        # # outs [[2*bs,c,h,w],[2*bs,c,h,w],[2*bs,c,h,w],[2*bs,c,h,w]]
        # mixed_outs = []
        # rgbs , ts = [o[:bs , : , : , :] for o in outs] , [o[bs:,:,:,:] for o in outs]
        # # Mix the features using binary masks
        # for rgb, t in zip(rgbs, ts):
        #     # Generate a binary mask with alternating 0s and 1s
        #     mask = (torch.arange( rgb.size(2) * rgb.size(3), device=rgb.device).float().reshape( 1 , 1, rgb.size(2), rgb.size(3)) % 2)
        #     mask = mask.expand(bs, 1, -1, -1)
        #     # Ensure mask is binary and differentiable
        #     mask = mask.requires_grad_(False)  # mask should not have gradients
        #     # Mix the features using the mask
        #     mixed = rgb * (1 - mask) + t * mask
        #     mixed_outs.append(mixed)
    
def generate_checkerboard_mask(height, width):
    """
    生成一个交替的0-1掩码
    :param height: int, 掩码的高度
    :param width: int, 掩码的宽度
    :return: torch.Tensor, 形状为[2, h, w]，值为0或1
    """
    mask0 = np.indices((height, width)).sum(axis=0) % 2
    mask1 = 1 - mask0
    mask0 = torch.tensor(mask0, dtype=torch.float32).unsqueeze(0)
    mask1 = torch.tensor(mask1, dtype=torch.float32).unsqueeze(0)
    mask = torch.cat([mask0, mask1], dim=0)
    return mask.clone().detach()

def blend_features(rgb_feature, t_feature, mask):
    """
    根据掩码混合RGB和T特征
    :param rgb_feature: torch.Tensor, 形状为[bs, c, h, w]
    :param t_feature: torch.Tensor, 形状为[bs, c, h, w]
    :param mask: torch.Tensor, 形状为[2, h, w]
    :return: torch.Tensor, 形状为[bs, c, h, w]的混合特征
    """
    bs, c, h, w = rgb_feature.size()
    assert c % 2 == 0 , "the channel of input feature must be even"
    mask = mask.to(rgb_feature.device)
    mask = mask.unsqueeze(0).repeat(bs, 1, 1, 1)  # 扩展到 [bs, 2, h, w]
    mask = mask.repeat(1, c // 2, 1, 1)  # 扩展到 [bs, c, h, w]
    
    blended_feature = rgb_feature * mask + t_feature * (1 - mask)
    return blended_feature