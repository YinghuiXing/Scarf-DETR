# Copyright (c) OpenMMLab. All rights reserved.

# 该类只能接受RGBT模态 不考虑单模态情况
from typing import List, Tuple, Union

import torch.nn as nn
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from torch import Tensor
import torch
from mmdet.registry import MODELS
from mmdet.utils import OptConfigType, OptMultiConfig
import torch.nn.functional as F

class SwiGLUConvModule(nn.Module):
    """
    Channel Mapper based on SwiGLU FFN structure implemented via 1x1 convolutions.
    """
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        expansion_ratio: float = 2.0, 
        conv_cfg: OptConfigType = None, 
        norm_cfg: OptConfigType = None, 
        act_cfg: OptConfigType = None,
        bias: Union[bool, str] = 'auto'
    ):
        super().__init__()
        
        # 1. 确定中间升维的通道数 C_mid
        # Transformer FFN 通常是 4X，这里使用 out_channels * expansion_ratio 进行升维
        out_channels_mid = int(out_channels * expansion_ratio)

        # 2. 对应 FFN 的 W1 和 W3 (输入 C_in, 输出 C_mid)
        self.w1_conv = ConvModule(in_channels, out_channels_mid, kernel_size=1, conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=None, bias=bias)
        self.w3_conv = ConvModule(in_channels, out_channels_mid, kernel_size=1, conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=None, bias=bias)
        
        # 3. 对应 FFN 的 W2 (输入 C_mid, 输出 C_out)
        self.w2_conv = ConvModule(out_channels_mid, out_channels, kernel_size=1, conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        # x.shape: (N, C_in, H, W)
        x1 = self.w1_conv(x)  
        x3 = self.w3_conv(x)  
        
        # SwiGLU: SiLU(x1) * x3
        output = F.silu(x1) * x3
        
        # W2 降维
        output = self.w2_conv(output) 
        
        return output  # 因为降维形状改变 所以无法添加残差
    

@MODELS.register_module()
class RGBT_ChannelMapper(BaseModule):
    """
    Channel Mapper using SwiGLU FFN structure with shared weights 
    for all modalities (V, IR, or single-modal) by concatenating 
    features along the batch dimension.
    """

    def __init__(
        self,
        in_channels: List[int],
        out_channels: int,
        expansion_ratio: float = 4.0, # SwiGLU FFN的中间维度扩张比例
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
            
        # 共享的 SwiGLU 映射器
        self.convs = nn.ModuleList()
        for in_channel in in_channels:
            # 使用 SwiGLUConvModule 替换原有的 ConvModule
            self.convs.append(
                SwiGLUConvModule(
                    in_channel,
                    out_channels,
                    expansion_ratio=expansion_ratio, # 引入新的超参数
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg,
                    bias=bias))
            
        # 共享的 extra_convs (使用常规 ConvModule，通常是 3x3 stride=2)
        if num_outs > len(in_channels):
            self.extra_convs = nn.ModuleList()
            for i in range(len(in_channels), num_outs):
                in_channel = in_channels[-1] if i == len(in_channels) else out_channels
                self.extra_convs.append(
                    ConvModule(
                        in_channel,
                        out_channels,
                        3, # 通常是 3x3 卷积用于降采样
                        stride=2,
                        padding=1,
                        conv_cfg=conv_cfg,
                        norm_cfg=norm_cfg,
                        act_cfg=act_cfg,
                        bias=bias))


    def forward(self, inputs: List[Tuple[Tensor]]) -> Tuple[Tensor]:
        """Forward function. Inputs are expected to be either [V_features, IR_features] or [Single_modal_features]."""
        
        # 双模态输入：[V_features, IR_features]
        if len(inputs) == 2 :
            rgbs , ts = inputs[0] , inputs[1]  
            assert len(rgbs) == len(self.convs)
            
            # 1. 在 Batch 维度拼接 (V 和 IR 共享参数)
            # outs: List of Tensors, each shape (2*bs, C_out, H, W)
            outs = [self.convs[i](torch.cat([rgbs[i],ts[i]],dim=0)) for i in range(len(rgbs))]
            
            # 2. 处理 extra_convs
            if self.extra_convs:
                # 注意：extra_convs 必须接收与 neck 层相同的输入形式 (即拼接后的特征)
                for i in range(len(self.extra_convs)):
                    if i == 0:
                        # 第一个额外卷积的输入是最后一个backbone特征的拼接
                        outs.append(self.extra_convs[i](torch.cat([rgbs[-1],ts[-1]],dim=0)))
                    else:
                        # 后续额外卷积的输入是前一个 extra_conv 的输出
                        outs.append(self.extra_convs[i](outs[-1]))
            
            # 3. 拆分回 V 和 IR
            bs = rgbs[0].size(0)
            rgbs_out = [o[:bs , : , : , :] for o in outs] 
            ts_out = [o[bs:,:,:,:] for o in outs]
            
            return [rgbs_out , ts_out]
            
        # 单模态输入：[Single_modal_features]
        elif len(inputs) == 1 :
            # 沿用原逻辑：单模态特征直接通过共享权重
            single_modals = inputs[0]
            assert len(single_modals) == len(self.convs)
            
            outs = [self.convs[i](single_modals[i]) for i in range(len(single_modals))]
            
            if self.extra_convs:
                for i in range(len(self.extra_convs)):
                    if i == 0:
                        outs.append(self.extra_convs[0](single_modals[-1]))
                    else:
                        outs.append(self.extra_convs[i](outs[-1]))
                        
            return [outs]
        else:
            # 保持鲁棒性
            raise ValueError(f"Input must be List[Tuple[Tensor]] with length 1 or 2, but got {len(inputs)}")
        
        
    
    
    
    
    
    
# @MODELS.register_module()
# class RGBT_ChannelMapper(BaseModule):
#     """Channel Mapper to reduce/increase channels of backbone features.

#     This is used to reduce/increase channels of backbone features.

#     Args:
#         in_channels (List[int]): Number of input channels per scale.
#         out_channels (int): Number of output channels (used at each scale).
#         kernel_size (int, optional): kernel_size for reducing channels (used
#             at each scale). Default: 3.
#         conv_cfg (:obj:`ConfigDict` or dict, optional): Config dict for
#             convolution layer. Default: None.
#         norm_cfg (:obj:`ConfigDict` or dict, optional): Config dict for
#             normalization layer. Default: None.
#         act_cfg (:obj:`ConfigDict` or dict, optional): Config dict for
#             activation layer in ConvModule. Default: dict(type='ReLU').
#         bias (bool | str): If specified as `auto`, it will be decided by the
#             norm_cfg. Bias will be set as True if `norm_cfg` is None, otherwise
#             False. Default: "auto".
#         num_outs (int, optional): Number of output feature maps. There would
#             be extra_convs when num_outs larger than the length of in_channels.
#         init_cfg (:obj:`ConfigDict` or dict or list[:obj:`ConfigDict` or dict],
#             optional): Initialization config dict.
#     Example:
#         >>> import torch
#         >>> in_channels = [2, 3, 5, 7]
#         >>> scales = [340, 170, 84, 43]
#         >>> inputs = [torch.rand(1, c, s, s)
#         ...           for c, s in zip(in_channels, scales)]
#         >>> self = ChannelMapper(in_channels, 11, 3).eval()
#         >>> outputs = self.forward(inputs)
#         >>> for i in range(len(outputs)):
#         ...     print(f'outputs[{i}].shape = {outputs[i].shape}')
#         outputs[0].shape = torch.Size([1, 11, 340, 340])
#         outputs[1].shape = torch.Size([1, 11, 170, 170])
#         outputs[2].shape = torch.Size([1, 11, 84, 84])
#         outputs[3].shape = torch.Size([1, 11, 43, 43])
#     """

#     def __init__(
#         self,
#         in_channels: List[int],
#         out_channels: int,
#         kernel_size: int = 3,
#         conv_cfg: OptConfigType = None,
#         norm_cfg: OptConfigType = None,
#         act_cfg: OptConfigType = dict(type='ReLU'),
#         bias: Union[bool, str] = 'auto',
#         num_outs: int = None,
#         init_cfg: OptMultiConfig = dict(
#             type='Xavier', layer='Conv2d', distribution='uniform')
#     ) -> None:
#         super().__init__(init_cfg=init_cfg)
#         assert isinstance(in_channels, list)
#         self.extra_convs = None
#         if num_outs is None:
#             num_outs = len(in_channels)
#         self.convs = nn.ModuleList()
#         for in_channel in in_channels:
#             self.convs.append(
#                 ConvModule(
#                     in_channel,
#                     out_channels,
#                     kernel_size,
#                     padding=(kernel_size - 1) // 2,
#                     conv_cfg=conv_cfg,
#                     norm_cfg=norm_cfg,
#                     act_cfg=act_cfg,
#                     bias=bias))
#         if num_outs > len(in_channels):
#             self.extra_convs = nn.ModuleList()
#             for i in range(len(in_channels), num_outs):
#                 if i == len(in_channels):
#                     in_channel = in_channels[-1]
#                 else:
#                     in_channel = out_channels
#                 self.extra_convs.append(
#                     ConvModule(
#                         in_channel,
#                         out_channels,
#                         3,
#                         stride=2,
#                         padding=1,
#                         conv_cfg=conv_cfg,
#                         norm_cfg=norm_cfg,
#                         act_cfg=act_cfg,
#                         bias=bias))

#     def forward(self, inputs: List[Tuple[Tensor]]) -> Tuple[Tensor]:
#         """Forward function."""
#         assert len(inputs[0]) == len(self.convs)
#         if len(inputs) == 2 :
#             # inputs  [[tensor0,...,3],[tensor0,...,3]]
#             rgbs , ts = inputs[0] , inputs[1]  # rgbs [[bs,c,h0,w0],[bs,c,h1,w1],[bs,c,h2,w2],[bs,c,h3,w3]]
#             bs = rgbs[0].size(0)
#             outs = [self.convs[i](torch.cat([rgbs[i],ts[i]],dim=0)) for i in range(len(rgbs))]
#             if self.extra_convs:
#                 for i in range(len(self.extra_convs)):
#                     if i == 0:
#                         outs.append(self.extra_convs[0](torch.cat([rgbs[-1],ts[-1]],dim=0)))
#                     else:
#                         outs.append(self.extra_convs[i](outs[-1]))
#             # outs [[2*bs,c,h,w],[2*bs,c,h,w],[2*bs,c,h,w],[2*bs,c,h,w]]
#             rgbs , ts = [o[:bs , : , : , :] for o in outs] , [o[bs:,:,:,:] for o in outs]
#             return [rgbs , ts]
#         else :
#             # inputs [tensor0,...,3]
#             inputs = inputs[0]
#             outs = [self.convs[i](inputs[i]) for i in range(len(inputs))]
#             if self.extra_convs:
#                 for i in range(len(self.extra_convs)):
#                     if i == 0:
#                         outs.append(self.extra_convs[0](inputs[-1]))
#                     else:
#                         outs.append(self.extra_convs[i](outs[-1]))
#             return [outs]

