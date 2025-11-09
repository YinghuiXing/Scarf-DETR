import math
from pickle import NONE
from re import I
from typing import Dict, Optional, Tuple , List , Union
import copy
from weakref import ref
from numpy import cross
from typing_extensions import Self
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.init import normal_
from typing import Union
from mmdet.registry import MODELS
from mmdet.models.detectors.dino import DINO
from mmdet.structures import SampleList
from mmdet.structures import OptSampleList
from mmdet.utils import OptConfigType
from mmengine.optim import OptimWrapper
from mmengine.runner.checkpoint import CheckpointLoader , load_state_dict
from collections import OrderedDict
from mmdet.models.layers import ( 
    DeformableDetrTransformerEncoder,
    DinoTransformerDecoder 
)
from .utils import MLP, coordinate_to_encoding, inverse_sigmoid
from typing import Optional, no_type_check
from mmengine.utils import deprecated_api_warning
import random 
# Copyright (c) OpenMMLab. All rights reserved.
import warnings
from typing import Tuple, Union
import mmengine
import torch
from mmcv.cnn import build_norm_layer
from mmengine.model import BaseModule
from torch import Tensor, nn
from mmcv.cnn.bricks.transformer import FFN, MultiheadAttention
from mmcv.ops import MultiScaleDeformableAttention
from mmengine.model import ModuleList
from mmengine.model import BaseModule, constant_init, xavier_init
from mmcv.utils import IS_CUDA_AVAILABLE, IS_MLU_AVAILABLE, IS_NPU_AVAILABLE
from mmcv.ops import MultiScaleDeformableAttention , MultiScaleDeformableAttnFunction

try:
    from fairscale.nn.checkpoint import checkpoint_wrapper
except Exception:
    checkpoint_wrapper = None
from mmdet.models.layers import (
    DeformableDetrTransformerEncoderLayer , 
    DetrTransformerEncoderLayer ,
    DetrTransformerDecoderLayer ,
    DetrTransformerEncoder , 
)


USE_SWIGLU = True

class SELayer(nn.Module):
    """
    Squeeze-and-Excitation (SE) Block for Channel Attention.
    它接收 (B, N, C) 的输入，并返回 (B, N, C) 的输出。
    """
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        # Squeeze: (B, N, C) -> (B, C, N) -> (B, C, 1)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        # Excitation: (B, C, 1) -> (B, C, 1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: Tensor) -> Tensor:
        b, n, c = x.shape
        # Squeeze & Excitation
        # x.transpose(1, 2) -> (B, C, N)
        # self.avg_pool(...) -> (B, C, 1)
        # .view(b, c) -> (B, C)
        y = self.avg_pool(x.transpose(1, 2)).view(b, c)
        
        # self.fc(y) -> (B, C)
        # .view(b, c, 1) -> (B, C, 1)
        y = self.fc(y).view(b, c, 1)
        
        # Scale: (B, N, C) * (B, 1, C)
        return x * y.transpose(1, 2).expand_as(x)


class Aux_DeformableDetrTransformerEncoderLayer(DeformableDetrTransformerEncoderLayer):
    """Encoder layer of Deformable DETR."""

    def forward(self, 
                query: Tensor, 
                query_pos: Tensor,
                key_padding_mask: Tensor, 
                **kwargs) -> Tensor:
        """Forward function of an encoder layer.

        Args:
            query (Tensor): The input query, has shape (bs, num_queries, dim).
            query_pos (Tensor): The positional encoding for query, with
                the same shape as `query`.
            key_padding_mask (Tensor): The `key_padding_mask` of `self_attn`
                input. ByteTensor. has shape (bs, num_queries).
        Returns:
            Tensor: forwarded results, has shape (bs, num_queries, dim).
        """
        # 其attn不用动  只需要改变其输入的query和value即可
        # query [2bs.num_feats, dim] 
        # value [2bs,num_feats, dim] 颠倒了模态
        value = torch.cat(torch.chunk(query, 2, dim=0)[::-1], dim=0)
        key_pos = torch.cat(torch.chunk(query_pos, 2, dim=0)[::-1], dim=0)
        query = self.self_attn(   # 执行交叉注意力
            query=query,
            key=value,
            value=value,
            query_pos=query_pos,
            key_pos=key_pos,
            key_padding_mask=key_padding_mask,
            **kwargs)
        query = self.norms[0](query)
        query = self.ffn(query)
        query = self.norms[1](query)

        return query

class Aux_DeformableDetrTransformerEncoder(DeformableDetrTransformerEncoder) : 
    
    def _init_layers(self) -> None:
        self.num_layers = 1
        self.layers = ModuleList([
            Aux_DeformableDetrTransformerEncoderLayer(**self.layer_cfg)
            for _ in range(self.num_layers)
        ])

        if self.num_cp > 0:
            if checkpoint_wrapper is None:
                raise NotImplementedError(
                    'If you want to reduce GPU memory usage, \
                    please install fairscale by executing the \
                    following command: pip install fairscale.')
            for i in range(self.num_cp):
                self.layers[i] = checkpoint_wrapper(self.layers[i])

        self.embed_dims = self.layers[0].embed_dims
        
        # 1. 通道注意力层 (SE)
        #    输入是拼接后的 512 维
        self.se_layers = nn.ModuleList(
            SELayer(channel=512, reduction=16) # reduction=16 是一个常用超参
            for _ in range(self.num_layers)
        )
        
        # 2. 空间门控层 (Gating)
        #    这会计算一个 (B, N_queries, 512) 的门控权重
        self.gating_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Linear(256, 512),
                nn.Sigmoid()
            ) for _ in range(self.num_layers)
        ])
        # 3. 最终的 FFN (保持不变, 用于降维)
        #    它仍然接收 512 维输入，输出 256 维
        self.merge_layers = nn.ModuleList(
            FeedForward(
                embed_dims = 512 , # vis ir 
                feedforward_channels= 512 * 2  , 
                change_dim=True,
                out_dims = 256 , 
                add_identity=False, # 
            )
            for _ in range(self.num_layers)
        )
        # self.out_norms = nn.ModuleList(
        #     nn.LayerNorm(self.embed_dims)
        #     for _ in range(2)
        # )
    
    def forward(self, 
                query: Tensor, 
                query_pos: Tensor,
                key_padding_mask: Tensor, 
                spatial_shapes: Tensor,
                level_start_index: Tensor, 
                valid_ratios: Tensor,
                **kwargs) -> Tensor:
        """Forward function of Transformer encoder.

        Args:
            query (Tensor): The input query, has shape (bs, num_queries, dim).
            query_pos (Tensor): The positional encoding for query, has shape
                (bs, num_queries, dim).
            key_padding_mask (Tensor): The `key_padding_mask` of `self_attn`
                input. ByteTensor, has shape (bs, num_queries).
            spatial_shapes (Tensor): Spatial shapes of features in all levels,
                has shape (num_levels, 2), last dimension represents (h, w).
            level_start_index (Tensor): The start index of each level.
                A tensor has shape (num_levels, ) and can be represented
                as [0, h_0*w_0, h_0*w_0+h_1*w_1, ...].
            valid_ratios (Tensor): The ratios of the valid width and the valid
                height relative to the width and the height of features in all
                levels, has shape (bs, num_levels, 2).

        Returns:
            Tensor: Output queries of Transformer encoder, which is also
            called 'encoder output embeddings' or 'memory', has shape
            (bs, num_queries, dim)
        """
        # 此时query为list [memory01, memory23, memory45]
        reference_points = self.get_encoder_reference_points(
            spatial_shapes, valid_ratios, device=query[0].device)

        outs = []
        for i , layer in enumerate(self.layers):
            outs.append(
                layer(   # layer内部实现了vis和ir在bs互换然后相互访问的机制
                    query=query[i].clone(),  
                    query_pos=query_pos,
                    key_padding_mask=key_padding_mask,
                    spatial_shapes=spatial_shapes,
                    level_start_index=level_start_index,
                    valid_ratios=valid_ratios,
                    reference_points=reference_points,
                    **kwargs)
            )
        
        # 1. 拼接 (2*B, N, 256) -> (B, N, 512)
        # outs[i] 现在的形状是 (B, N_queries, 512)
        fused_outs = [torch.cat(torch.chunk(outs[i], 2, dim=0), dim=2) for i in range(len(outs))]
        
        # --- START: 融合逻辑修改 ---
        
        gated_ca_outs = []
        for i in range(len(fused_outs)):
            
            # 原始的拼接特征
            fused_feat = fused_outs[i] # (B, N, 512)
            
            # 2. 应用通道注意力 (SELayer)
            #    (B, N, 512) -> (B, N, 512)
            ca_feat = self.se_layers[i](fused_feat)
            
            # 3. 计算空间门控
            #    我们让门控和通道注意力并行计算 (都使用 fused_feat)
            #    (B, N, 512) -> (B, N, 512)
            spatial_gate = self.gating_layers[i](fused_feat)
            
            # 4. 联合应用
            #    将通道调整后的特征 (ca_feat) 
            #    与 空间门控 (spatial_gate) 相乘
            gated_ca_feat = ca_feat * spatial_gate 
            gated_ca_outs.append(gated_ca_feat)

        # 5. 将最终的特征送入 FFN 进行降维
        #    (B, N, 512) -> (B, N, 256)
        final_outs = [self.merge_layers[i](gated_ca_outs[i], identity=None) for i in range(len(gated_ca_outs))]
        return final_outs

        # -------------- old code -----------------
        # 此时
        # outs = []
        # for i , layer in enumerate(self.layers):
        #     outs.append(
        #         layer(
        #             query=query[i].clone(),  
        #             query_pos=query_pos,
        #             key_padding_mask=key_padding_mask,
        #             spatial_shapes=spatial_shapes,
        #             level_start_index=level_start_index,
        #             valid_ratios=valid_ratios,
        #             reference_points=reference_points,
        #             **kwargs)
        #     )
        # # 使用fuse_layers合并并降维
        # outs = [torch.cat(torch.chunk(outs[i], 2, dim=0), dim=2) for i in range(len(outs))]
        # outs = [self.merge_layers[i](outs[i],identity=None) for i in range(len(outs))]
        # # outs[0] 是enc.1输出
        # # outs[1] 是enc.3输出
        # # outs[2] 是enc.5输出
        # return outs


class Uni_DeformableDetrTransformerEncoder(DeformableDetrTransformerEncoder):
    
    # init和父类一样 
    # out_ind = {1,3,5}
    out_ind = {5} 
    def forward(self, 
                query: Tensor, 
                query_pos: Tensor,
                key_padding_mask: Tensor, 
                spatial_shapes: Tensor,
                level_start_index: Tensor, 
                valid_ratios: Tensor,
                **kwargs) -> Tensor:
        """Forward function of Transformer encoder.

        Args:
            query (Tensor): The input query, has shape (bs, num_queries, dim).
            query_pos (Tensor): The positional encoding for query, has shape
                (bs, num_queries, dim).
            key_padding_mask (Tensor): The `key_padding_mask` of `self_attn`
                input. ByteTensor, has shape (bs, num_queries).
            spatial_shapes (Tensor): Spatial shapes of features in all levels,
                has shape (num_levels, 2), last dimension represents (h, w).
            level_start_index (Tensor): The start index of each level.
                A tensor has shape (num_levels, ) and can be represented
                as [0, h_0*w_0, h_0*w_0+h_1*w_1, ...].
            valid_ratios (Tensor): The ratios of the valid width and the valid
                height relative to the width and the height of features in all
                levels, has shape (bs, num_levels, 2).

        Returns:
            Tensor: Output queries of Transformer encoder, which is also
            called 'encoder output embeddings' or 'memory', has shape
            (bs, num_queries, dim)
        """
        reference_points = self.get_encoder_reference_points(
            spatial_shapes, valid_ratios, device=query.device)
        outs = []
        for i , layer in enumerate(self.layers):
            query = layer(
                query=query,
                query_pos=query_pos,
                key_padding_mask=key_padding_mask,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                reference_points=reference_points,
                **kwargs)
            if i in self.out_ind :
                outs.append(query.clone()) # query shape [2bs,sum(hw),dim] 
        return outs  # 下标小的特征早  下标大的特征晚



class Fusion_DinoTransformerDecoder(DinoTransformerDecoder):
    
    # 从参数定义上看  和父类是一样的
    

    def forward(self, 
                query: Tensor, 
                value: Tensor, 
                key_padding_mask: Tensor,
                reference_points: Tensor,
                spatial_shapes: Tensor, 
                level_start_index: Tensor,
                valid_ratios: Tensor, 
                reg_branches: nn.ModuleList,
                self_attn_mask: Tensor,
                **kwargs) -> Tuple[Tensor]:
        """Forward function of Transformer decoder.

        Args:
            query (Tensor): The input query, has shape (num_queries, bs, dim).
            value (Tensor): The input values, has shape (num_value, bs, dim).
            key_padding_mask (Tensor): The `key_padding_mask` of `self_attn`
                input. ByteTensor, has shape (num_queries, bs).
            self_attn_mask (Tensor): The attention mask to prevent information
                leakage from different denoising groups and matching parts, has
                shape (num_queries_total, num_queries_total). It is `None` when
                `self.training` is `False`.
            reference_points (Tensor): The initial reference, has shape
                (bs, num_queries, 4) with the last dimension arranged as
                (cx, cy, w, h).
            spatial_shapes (Tensor): Spatial shapes of features in all levels,
                has shape (num_levels, 2), last dimension represents (h, w).
            level_start_index (Tensor): The start index of each level.
                A tensor has shape (num_levels, ) and can be represented
                as [0, h_0*w_0, h_0*w_0+h_1*w_1, ...].
            valid_ratios (Tensor): The ratios of the valid width and the valid
                height relative to the width and the height of features in all
                levels, has shape (bs, num_levels, 2).
            reg_branches: (obj:`nn.ModuleList`): Used for refining the
                regression results.

        Returns:
            tuple[Tensor]: Output queries and references of Transformer
                decoder

            - query (Tensor): Output embeddings of the last decoder, has
              shape (num_queries, bs, embed_dims) when `return_intermediate`
              is `False`. Otherwise, Intermediate output embeddings of all
              decoder layers, has shape (num_decoder_layers, num_queries, bs,
              embed_dims).
            - reference_points (Tensor): The reference of the last decoder
              layer, has shape (bs, num_queries, 4)  when `return_intermediate`
              is `False`. Otherwise, Intermediate references of all decoder
              layers, has shape (num_decoder_layers, bs, num_queries, 4). The
              coordinates are arranged as (cx, cy, w, h)
        """
        intermediate = []
        intermediate_reference_points = [reference_points]
        
        # value : memory01,memory23,memory45
        # value = value[::-1] #  memory45 , memory23, memory01
        value = value[0]
        for lid, layer in enumerate(self.layers):
            
            if reference_points.shape[-1] == 4:
                reference_points_input = \
                    reference_points[:, :, None] * torch.cat(
                        [valid_ratios, valid_ratios], -1)[:, None]
            else:
                assert reference_points.shape[-1] == 2
                reference_points_input = \
                    reference_points[:, :, None] * valid_ratios[:, None]

            query_sine_embed = coordinate_to_encoding(
                reference_points_input[:, :, 0, :])
            query_pos = self.ref_point_head(query_sine_embed)

            # print(
            #     query.shape , 
            #     query_pos.shape,
            #     value[lid//2].shape,
            #     self_attn_mask.shape,
            #     spatial_shapes.shape,
            #     level_start_index.shape,
            #     valid_ratios.shape,
            #     reference_points_input.shape
            # )
            # exit()
            query = layer(
                query,  # [bs,num_query,dim] 
                query_pos=query_pos,  # [bs,num_query,dim]
                # value=value[lid//2],  # [bs, num_feats , dim ]
                value = value ,  
                key_padding_mask=key_padding_mask,
                self_attn_mask=self_attn_mask,  # dn_mask 防止dn信息泄露
                spatial_shapes=spatial_shapes,  # [4,2]
                level_start_index=level_start_index,  # [4,]
                valid_ratios=valid_ratios, # [2bs,4,2]
                reference_points=reference_points_input,  #  (bs, num_queries, 4)
                **kwargs)
            
            
            if reg_branches is not None :
                tmp = reg_branches[lid](query)
                assert reference_points.shape[-1] == 4
                new_reference_points = tmp + inverse_sigmoid(
                    reference_points, eps=1e-3)
                new_reference_points = new_reference_points.sigmoid()
                reference_points = new_reference_points.detach()
            
            # 返回中间结果
            if self.return_intermediate:
                intermediate.append(self.norm(query))
                intermediate_reference_points.append(new_reference_points)

        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(intermediate_reference_points) 

        return query, reference_points
             
        
    
# ------------------------------------ 工具类  don't modifiy ---------------------
class FeedForward(nn.Module):   
    def __init__(
        self,
        embed_dims: int,
        feedforward_channels: int,
        ffn_drop : float = 0.0 , 
        bias : bool = True , 
        add_identity : bool = True , 
        change_dim : bool = False ,
        out_dims : int = None , 
    ):
        super().__init__()


        self.embed_dims = embed_dims
        self.feedforward_channels = feedforward_channels
        self.out_dims = self.embed_dims
        if  change_dim :
            self.out_dims = out_dims


        self.w1 = nn.Linear(
            embed_dims,
            feedforward_channels,
            bias=bias,
        )
        self.w3 = nn.Linear(
            embed_dims,
            feedforward_channels,
            bias=bias,
        )
        self.w2 = nn.Linear(
            feedforward_channels,
            # embed_dims,
            self.out_dims,
            bias=bias,
        )
        self.add_identity = add_identity
        self.dropout = nn.Dropout(ffn_drop)
        self.reset_parameters()

    def forward(self, x: torch.Tensor , identity: torch.Tensor = None) -> torch.Tensor:
        # B S D
        x1 = self.w1(x.view_as(x))
        x3 = self.w3(x.view_as(x))
        output = self.w2(F.silu(x1) * x3)
        if not self.add_identity :
            if identity is not None : 
                raise RuntimeError("current FFN doesn't accept identity, because the add_identity is Fasle") 
            return output
        if self.embed_dims != self.out_dims and self.add_identity:
            raise RuntimeError("Cannot use add_identity when embed_dims != out_dims (changing dimension).")
        if self.add_identity and identity is None :
            identity = x 
        return self.dropout(output) + identity

    def reset_parameters(self, init_std=None, factor=1.0):
        in_init_std = init_std or (self.embed_dims ** (-0.5))
        out_init_std = init_std or (self.feedforward_channels ** (-0.5))
        in_init_std = in_init_std / factor
        out_init_std = out_init_std / factor
        for w in [self.w1, self.w3]:
            nn.init.trunc_normal_(
                w.weight,
                mean=0.0,
                std=in_init_std,
                a=-3 * in_init_std,
                b=3 * in_init_std,
            )
        nn.init.trunc_normal_(
            self.w2.weight,
            mean=0.0,
            std=out_init_std,
            a=-3 * out_init_std,
            b=3 * out_init_std,
        )

