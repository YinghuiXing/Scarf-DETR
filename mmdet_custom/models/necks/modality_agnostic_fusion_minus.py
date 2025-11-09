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
class RGBT_ModalityAgnosticFusionMinus(BaseModule):
   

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
            if i == 0 : 
                self.cross_attn.append(None)
                self.cross_attn_norm.append(None)
                self.ffns.append(None)
                self.ffns_norm.append(None)
                
                self.cross_attn2.append(None)
                self.cross_attn_norm2.append(None)
                self.ffns2.append(None)
                self.ffns_norm2.append(None)
            else :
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
            # outs[0]没有额外处理
        return tuple(outs)         