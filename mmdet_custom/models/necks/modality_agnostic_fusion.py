# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Tuple, Union
import random
import torch
import torch.nn as nn
from mmcv.cnn import build_norm_layer
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from torch import Tensor
from mmdet.registry import MODELS
from mmdet.utils import OptConfigType, OptMultiConfig
import numpy as np
from mmcv.cnn.bricks.transformer import FFN, MultiheadAttention

@MODELS.register_module()
class RGBT_ModalityAgnosticFusion(BaseModule):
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
        # norm_cfg: OptConfigType = None,
        norm_cfg: OptConfigType = dict(type='LN'),
        act_cfg: OptConfigType = dict(type='ReLU'),
        bias: Union[bool, str] = 'auto',
        num_outs: int = None,
        init_cfg: OptMultiConfig = dict(
            type='Xavier', layer='Conv2d', distribution='uniform'),
        cross_attn_cfg : OptConfigType = dict(
            embed_dims=256,
            num_heads=8,
            dropout=0.0,
            batch_first=True),
        ffn_cfg: OptConfigType = dict(
            embed_dims=256,
            feedforward_channels=1024,
            num_fcs=2,
            ffn_drop=0.,
            act_cfg=dict(type='ReLU', inplace=True),)
    )-> None:
        
        super().__init__(init_cfg=init_cfg)
        assert isinstance(in_channels, list)
        self.extra_convs = None
        if num_outs is None:
            num_outs = len(in_channels)
        self.convs = nn.ModuleList()
        for i , in_channel in enumerate(in_channels):
            self.convs.append(
                ConvModule(
                    in_channel,
                    out_channels,
                    kernel_size,
                    padding=(kernel_size - 1) // 2,
                    conv_cfg=conv_cfg,
                    norm_cfg=None,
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
        
        
        self.cross_attn = nn.ModuleList() 
        self.cross_attn_norm = nn.ModuleList()
        self.ffns = nn.ModuleList()
        self.ffns_norm = nn.ModuleList()
        self.cross_attn2 = nn.ModuleList() 
        self.cross_attn_norm2 = nn.ModuleList()
        self.ffns2 = nn.ModuleList()
        self.ffns_norm2 = nn.ModuleList()
        
        for i in range(len(in_channels)):
            self.cross_attn.append(MultiheadAttention(**cross_attn_cfg))
            self.cross_attn_norm.append(build_norm_layer(norm_cfg, out_channels)[1])
            self.ffns.append(FFN(**ffn_cfg))
            self.ffns_norm.append(build_norm_layer(norm_cfg, out_channels)[1])
            
            self.cross_attn2.append(MultiheadAttention(**cross_attn_cfg))
            self.cross_attn_norm2.append(build_norm_layer(norm_cfg, out_channels)[1])
            self.ffns2.append(FFN(**ffn_cfg))
            self.ffns_norm2.append(build_norm_layer(norm_cfg, out_channels)[1])
            

    def forward(self, inputs: List[Tuple[Tensor]]) -> Tuple[Tensor]:   # 生成和rgb（t）一样大小的二值mask，然后进行相乘 在空间维度上进行拼接
        """Forward function."""
        assert len(inputs[0]) == len(self.convs)  # 这个断言无论对健全模态还是缺失模态都适用
        
        keep = False
        bs = inputs[0][0].shape[0]
        if len(inputs) == 2 :  # 说明传递过来的是[[rgb的四个阶段特征], [t的四个阶段特征]] 
            keep = True 
            tmp = []
            for rgb_feature, t_feature in zip(inputs[0], inputs[1]):
                # 按照bs通道concat
                tmp.append(torch.cat([rgb_feature , t_feature] , dim = 0))  # size : 2 * bs , c , h , w 
            inputs = tmp 
        else : 
            inputs = inputs[0]
        # 执行对应尺寸的conv
        outs = [self.convs[i](inputs[i]) for i in range(len(inputs))]
        
        if keep :  # 切分feat, 执行CA
            # 除了第一层，其余的feat在bs互异堆叠  执行CA
            for i in range(1, len(outs)) :
                q = outs[i]   # rgb在前，t在后  shape:2*bs,c,h,w
                # 先将out沿着bs切分
                x , y = torch.split(outs[i] , bs , dim=0)
                kv = torch.cat([y,x],dim=0)
                # 然后将out1,out2(2*bs,c,h,w)分别展开成2*bs, h * w , c
                feat_shape = outs[i].shape[2:]  # h,w
                c = outs[i].shape[1]  # c
                q = q.view(-1, c , feat_shape[0] * feat_shape[1]).permute(0, 2, 1).contiguous()  # 2 * bs, h*w , c
                kv = kv.view(-1, c , feat_shape[0] * feat_shape[1]).permute(0, 2, 1).contiguous() # 2 * bs, h*w , c
                q = self.cross_attn[i](
                    query=q,
                    key=kv,
                    value=kv,
                    query_pos=None,
                    key_pos=None,
                    attn_mask=None,
                    key_padding_mask=None) # identity==None 那么自带残差连接
                q = self.cross_attn_norm[i](q)
                q = self.ffns[i](q) 
                q = self.ffns_norm[i](q) 
                
                # add another layer 
                q = self.cross_attn2[i](
                    query=q,
                    key=kv,
                    value=kv,
                    query_pos=None,
                    key_pos=None,
                    attn_mask=None,
                    key_padding_mask=None) # identity==None 那么自带残差连接
                q = self.cross_attn_norm2[i](q)
                q = self.ffns2[i](q) 
                q = self.ffns_norm2[i](q) 
                
                q = q.view(-1, feat_shape[0] , feat_shape[1] , c).permute(0, 3 ,1, 2).contiguous()  #  2 * bs , c , h , w 
                outs[i] = q[:bs] + q[bs:]
            # outs的outs[0] 需要outs[-1] 指导
            # 将outs[0]直接充当kv
            kv = outs[0]  # 2*bs,c,h,w
            q = torch.cat([outs[-1] , outs[-1]] , dim = 0)  #2*bs,c,h,w
            q_hw_shape = q.shape[2:] 
            kv_hw_shape = kv.shape[2:]
            
            q = q.view(-1, c , q_hw_shape[0] * q_hw_shape[1]).permute(0, 2, 1).contiguous()  # 2 * bs, h*w , c
            kv = kv.view(-1, c , kv_hw_shape[0] * kv_hw_shape[1]).permute(0, 2, 1).contiguous() # 2 * bs, h*w , c
            q = self.cross_attn[0](
                query=q,
                key=kv,
                value=kv,
                query_pos=None,
                key_pos=None,
                attn_mask=None,
                key_padding_mask=None) 
            q = self.cross_attn_norm[0](q)
            q = self.ffns[0](q) 
            q = self.ffns_norm[0](q) 
            
            # add another layer
            q = self.cross_attn2[0](
                    query=q,
                    key=kv,
                    value=kv,
                    query_pos=None,
                    key_pos=None,
                    attn_mask=None,
                    key_padding_mask=None) # identity==None 那么自带残差连接
            q = self.cross_attn_norm2[0](q)
            q = self.ffns2[0](q) 
            q = self.ffns_norm2[0](q) 
            
            
            q = q.view(-1, q_hw_shape[0] , q_hw_shape[1] , c).permute(0, 3 ,1, 2).contiguous()  #  2 * bs , c , h , w 
            # 然后q双线性插值成outs[0]的hw
            q = nn.functional.interpolate(q , size = kv_hw_shape , mode="bilinear") #  2 * bs , c , kv_h , kv_w
            outs[0] = q * outs[0] + outs[0]  # (2 * bs , c , kv_h , kv_w)  * (2 * bs , c , kv_h , kv_w)  +  (2 * bs , c , kv_h , kv_w)
            outs[0] = outs[0][:bs] + outs[0][bs:] # bs , c , kv_h , kv_w 
        else : # 执行SA
            for i in range(1,len(outs)) :
                q = outs[i] # bs,c,h,w
                feat_shape = q.shape[2:] # h , w
                c= q.shape[1] 
                q = q.view(-1, c , feat_shape[0] * feat_shape[1]).permute(0, 2, 1).contiguous()
                q = self.cross_attn[i](  # 执行的SA
                    query=q,
                    key=q,
                    value=q,
                    query_pos=None,
                    key_pos=None,
                    attn_mask=None,
                    key_padding_mask=None)
                q = self.cross_attn_norm[i](q)
                q = self.ffns[i](q) 
                q = self.ffns_norm[i](q) 
                
                # add another layer 
                q = self.cross_attn2[i](
                    query=q,
                    key=q,
                    value=q,
                    query_pos=None,
                    key_pos=None,
                    attn_mask=None,
                    key_padding_mask=None) # identity==None 那么自带残差连接
                q = self.cross_attn_norm2[i](q)
                q = self.ffns2[i](q) 
                q = self.ffns_norm2[i](q) 
                
                
                q = q.view(-1, feat_shape[0] , feat_shape[1] , c).permute(0, 3 ,1, 2).contiguous()
                outs[i] = q 
            # 将outs[0]直接充当kv
            kv = outs[0]  # bs,c,h,w
            q = outs[-1]  # bs,c,h,w
            q_hw_shape = q.shape[2:] 
            kv_hw_shape = kv.shape[2:]
            
            q = q.view(-1, c , q_hw_shape[0] * q_hw_shape[1]).permute(0, 2, 1).contiguous()  #  bs, h*w , c
            kv = kv.view(-1, c , kv_hw_shape[0] * kv_hw_shape[1]).permute(0, 2, 1).contiguous() #  bs, h*w , c
            q = self.cross_attn[0](
                query=q,
                key=kv,
                value=kv,
                query_pos=None,
                key_pos=None,
                attn_mask=None,
                key_padding_mask=None) 
            q = self.cross_attn_norm[0](q)
            q = self.ffns[0](q)
            q = self.ffns_norm[0](q) 
            
            # add another layer
            q = self.cross_attn2[0](
                    query=q,
                    key=kv,
                    value=kv,
                    query_pos=None,
                    key_pos=None,
                    attn_mask=None,
                    key_padding_mask=None) # identity==None 那么自带残差连接
            q = self.cross_attn_norm2[0](q)
            q = self.ffns2[0](q) 
            q = self.ffns_norm2[0](q) 
            
            
            
            q = q.view(-1, q_hw_shape[0] , q_hw_shape[1] , c).permute(0, 3 ,1, 2).contiguous()  # bs , c , h , w 
            # 然后q双线性插值成outs[0]的hw
            q = nn.functional.interpolate(q , size = kv_hw_shape , mode="bilinear") #   bs , c , kv_h , kv_w
            outs[0] = q * outs[0] + outs[0]  # (bs , c , kv_h , kv_w)  * (bs , c , kv_h , kv_w)  +  (bs , c , kv_h , kv_w)
        return tuple(outs)         