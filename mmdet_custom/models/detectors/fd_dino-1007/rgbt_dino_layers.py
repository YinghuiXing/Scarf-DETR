import math
from pickle import NONE
from typing import Dict, Optional, Tuple , List , Union
import copy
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
import random 
# Copyright (c) OpenMMLab. All rights reserved.
import warnings
from typing import Tuple, Union

import torch
from mmcv.cnn import build_norm_layer
from mmengine.model import BaseModule
from torch import Tensor, nn
from mmcv.cnn.bricks.transformer import FFN, MultiheadAttention
from mmcv.ops import MultiScaleDeformableAttention
from mmengine.model import ModuleList


# 仅供参考  普通的detr解码器结构  可参考内容  交叉注意力
class DetrTransformerDecoderLayer(BaseModule):
    """Implements decoder layer in DETR transformer.

    Args:
        self_attn_cfg (:obj:`ConfigDict` or dict, optional): Config for self
            attention.
        cross_attn_cfg (:obj:`ConfigDict` or dict, optional): Config for cross
            attention.
        ffn_cfg (:obj:`ConfigDict` or dict, optional): Config for FFN.
        norm_cfg (:obj:`ConfigDict` or dict, optional): Config for
            normalization layers. All the layers will share the same
            config. Defaults to `LN`.
        init_cfg (:obj:`ConfigDict` or dict, optional): Config to control
            the initialization. Defaults to None.
    """

    def __init__(self,
                 self_attn_cfg: OptConfigType = dict(
                     embed_dims=256,
                     num_heads=8,
                     dropout=0.0,
                     batch_first=True),
                 cross_attn_cfg: OptConfigType = dict(
                     embed_dims=256,
                     num_heads=8,
                     dropout=0.0,
                     batch_first=True),
                 ffn_cfg: OptConfigType = dict(
                     embed_dims=256,
                     feedforward_channels=1024,
                     num_fcs=2,
                     ffn_drop=0.,
                     act_cfg=dict(type='ReLU', inplace=True),
                 ),
                 norm_cfg: OptConfigType = dict(type='LN'),
                 init_cfg: OptConfigType = None) -> None:

        super().__init__(init_cfg=init_cfg)

        self.self_attn_cfg = self_attn_cfg
        self.cross_attn_cfg = cross_attn_cfg
        if 'batch_first' not in self.self_attn_cfg:
            self.self_attn_cfg['batch_first'] = True
        else:
            assert self.self_attn_cfg['batch_first'] is True, 'First \
            dimension of all DETRs in mmdet is `batch`, \
            please set `batch_first` flag.'

        if 'batch_first' not in self.cross_attn_cfg:
            self.cross_attn_cfg['batch_first'] = True
        else:
            assert self.cross_attn_cfg['batch_first'] is True, 'First \
            dimension of all DETRs in mmdet is `batch`, \
            please set `batch_first` flag.'

        self.ffn_cfg = ffn_cfg
        self.norm_cfg = norm_cfg
        self._init_layers()

    def _init_layers(self) -> None:
        """Initialize self-attention, FFN, and normalization."""
        self.self_attn = MultiheadAttention(**self.self_attn_cfg)
        self.cross_attn = MultiheadAttention(**self.cross_attn_cfg)
        self.embed_dims = self.self_attn.embed_dims
        self.ffn = FFN(**self.ffn_cfg)
        norms_list = [
            build_norm_layer(self.norm_cfg, self.embed_dims)[1]
            for _ in range(3)
        ]
        self.norms = ModuleList(norms_list)

    def forward(self,
                query: Tensor,
                key: Tensor = None,
                value: Tensor = None,
                query_pos: Tensor = None,
                key_pos: Tensor = None,
                self_attn_mask: Tensor = None,
                cross_attn_mask: Tensor = None,
                key_padding_mask: Tensor = None,
                **kwargs) -> Tensor:
        """
        Args:
            query (Tensor): The input query, has shape (bs, num_queries, dim).
            key (Tensor, optional): The input key, has shape (bs, num_keys,
                dim). If `None`, the `query` will be used. Defaults to `None`.
            value (Tensor, optional): The input value, has the same shape as
                `key`, as in `nn.MultiheadAttention.forward`. If `None`, the
                `key` will be used. Defaults to `None`.
            query_pos (Tensor, optional): The positional encoding for `query`,
                has the same shape as `query`. If not `None`, it will be added
                to `query` before forward function. Defaults to `None`.
            key_pos (Tensor, optional): The positional encoding for `key`, has
                the same shape as `key`. If not `None`, it will be added to
                `key` before forward function. If None, and `query_pos` has the
                same shape as `key`, then `query_pos` will be used for
                `key_pos`. Defaults to None.
            self_attn_mask (Tensor, optional): ByteTensor mask, has shape
                (num_queries, num_keys), as in `nn.MultiheadAttention.forward`.
                Defaults to None.
            cross_attn_mask (Tensor, optional): ByteTensor mask, has shape
                (num_queries, num_keys), as in `nn.MultiheadAttention.forward`.
                Defaults to None.
            key_padding_mask (Tensor, optional): The `key_padding_mask` of
                `self_attn` input. ByteTensor, has shape (bs, num_value).
                Defaults to None.

        Returns:
            Tensor: forwarded results, has shape (bs, num_queries, dim).
        """

        query = self.self_attn(
            query=query,
            key=query,
            value=query,
            query_pos=query_pos,
            key_pos=query_pos,
            attn_mask=self_attn_mask,
            **kwargs)
        query = self.norms[0](query)
        query = self.cross_attn(
            query=query,
            key=key,
            value=value,
            query_pos=query_pos,
            key_pos=key_pos,
            attn_mask=cross_attn_mask,
            key_padding_mask=key_padding_mask,
            **kwargs)
        query = self.norms[1](query)
        query = self.ffn(query)
        query = self.norms[2](query)

        return query

# 仅供参考
class DeformableDetrTransformerDecoderLayer(DetrTransformerDecoderLayer):
    """Decoder layer of Deformable DETR."""

    def _init_layers(self) -> None:
        """Initialize self_attn, cross-attn, ffn, and norms."""
        self.self_attn = MultiheadAttention(**self.self_attn_cfg)
        self.cross_attn = MultiScaleDeformableAttention(**self.cross_attn_cfg)
        self.embed_dims = self.self_attn.embed_dims
        self.ffn = FeedForward(**self.ffn_cfg)
        # self.ffn = FFN(**self.ffn_cfg)
        norms_list = [
            build_norm_layer(self.norm_cfg, self.embed_dims)[1]
            for _ in range(3)
        ]
        self.norms = ModuleList(norms_list)



# 我们的decoder采用的解码器层
class RGBT_DeformableDetrTransformerDecoderLayer(DeformableDetrTransformerDecoderLayer):
    """Decoder layer of Deformable DETR."""
    
    
    def _init_layers(self) -> None:
        """Initialize self_attn, cross-attn, ffn, and norms."""
        self.self_attn = MultiheadAttention(**self.self_attn_cfg)
        self.cross_attn = MultiScaleDeformableAttention(**self.cross_attn_cfg)
        self.embed_dims = self.self_attn.embed_dims
        self.ffn = FeedForward(**self.ffn_cfg)
        norms_list = [
            build_norm_layer(self.norm_cfg, self.embed_dims)[1]
            for _ in range(3)
        ]
        self.norms = ModuleList(norms_list)

    
    def forward(self,
                query: Tensor,
                key: Tensor = None,
                value: Tensor = None,
                query_pos: Tensor = None,
                key_pos: Tensor = None,
                self_attn_mask: Tensor = None,
                cross_attn_mask: Tensor = None,
                key_padding_mask: Tensor = None,
                **kwargs) -> Tensor:
        """
        Args:
            query (Tensor): The input query, has shape (bs, num_queries, dim).
            key (Tensor, optional): The input key, has shape (bs, num_keys,
                dim). If `None`, the `query` will be used. Defaults to `None`.
            value (Tensor, optional): The input value, has the same shape as
                `key`, as in `nn.MultiheadAttention.forward`. If `None`, the
                `key` will be used. Defaults to `None`.
            query_pos (Tensor, optional): The positional encoding for `query`,
                has the same shape as `query`. If not `None`, it will be added
                to `query` before forward function. Defaults to `None`.
            key_pos (Tensor, optional): The positional encoding for `key`, has
                the same shape as `key`. If not `None`, it will be added to
                `key` before forward function. If None, and `query_pos` has the
                same shape as `key`, then `query_pos` will be used for
                `key_pos`. Defaults to None.
            self_attn_mask (Tensor, optional): ByteTensor mask, has shape
                (num_queries, num_keys), as in `nn.MultiheadAttention.forward`.
                Defaults to None.
            cross_attn_mask (Tensor, optional): ByteTensor mask, has shape
                (num_queries, num_keys), as in `nn.MultiheadAttention.forward`.
                Defaults to None.
            key_padding_mask (Tensor, optional): The `key_padding_mask` of
                `self_attn` input. ByteTensor, has shape (bs, num_value).
                Defaults to None.

        Returns:
            Tensor: forwarded results, has shape (bs, num_queries, dim).
        """
        
        query = self.self_attn(
            query=query,
            key=query,
            value=query,
            query_pos=query_pos,
            key_pos=query_pos,
            attn_mask=self_attn_mask,
            **kwargs)
        query = self.norms[0](query)
        query = self.cross_attn(
            query=query,
            key=key,
            value=value,
            query_pos=query_pos,
            key_pos=key_pos,
            attn_mask=cross_attn_mask,
            key_padding_mask=key_padding_mask,
            **kwargs)
        query = self.norms[1](query)
        query = self.ffn(query)  + query
        query = self.norms[2](query)

        return query


# 我们的decoder采用的解码器层
class RGBT_FusionDecoderLayer(DetrTransformerDecoderLayer):
    """Decoder layer of Deformable DETR."""
    def _init_layers(self) -> None:
        """Initialize self-attention, FFN, and normalization."""
        self.self_attn = MultiheadAttention(**self.self_attn_cfg)
        self.cross_attn = MultiheadAttention(**self.self_attn_cfg)
        self.embed_dims = self.self_attn.embed_dims
        self.ffn = FeedForward(**self.ffn_cfg)
        norms_list = [
            build_norm_layer(self.norm_cfg, self.embed_dims)[1]
            for _ in range(3)
        ]
        self.norms = ModuleList(norms_list)


    def forward(self,
                query: Tensor,
                key: Tensor = None,
                value: Tensor = None,
                query_pos: Tensor = None,
                key_pos: Tensor = None,
                self_attn_mask: Tensor = None,
                cross_attn_mask: Tensor = None,
                key_padding_mask: Tensor = None,
                dn_mask_only : Tensor = None ,
                **kwargs) -> Tensor:
        """
        Args:
            query (Tensor): The input query, has shape (bs, num_queries, dim).
            key (Tensor, optional): The input key, has shape (bs, num_keys,
                dim). If `None`, the `query` will be used. Defaults to `None`.
            value (Tensor, optional): The input value, has the same shape as
                `key`, as in `nn.MultiheadAttention.forward`. If `None`, the
                `key` will be used. Defaults to `None`.
            query_pos (Tensor, optional): The positional encoding for `query`,
                has the same shape as `query`. If not `None`, it will be added
                to `query` before forward function. Defaults to `None`.
            key_pos (Tensor, optional): The positional encoding for `key`, has
                the same shape as `key`. If not `None`, it will be added to
                `key` before forward function. If None, and `query_pos` has the
                same shape as `key`, then `query_pos` will be used for
                `key_pos`. Defaults to None.
            self_attn_mask (Tensor, optional): ByteTensor mask, has shape
                (num_queries, num_keys), as in `nn.MultiheadAttention.forward`.
                Defaults to None.
            cross_attn_mask (Tensor, optional): ByteTensor mask, has shape
                (num_queries, num_keys), as in `nn.MultiheadAttention.forward`.
                Defaults to None.
            key_padding_mask (Tensor, optional): The `key_padding_mask` of
                `self_attn` input. ByteTensor, has shape (bs, num_value).
                Defaults to None.

        Returns:
            Tensor: forwarded results, has shape (bs, num_queries, dim).
        """
        # --------------------------------
        # 现在将value展平成一个序列
        bs , num_q , dim = value.shape
        value = value.view( bs//2 ,  2 * num_q , dim )
        
        num_dn_queries = dn_mask_only.shape[0]  if dn_mask_only is not None else 0 
        num_matching_queries = num_q - num_dn_queries
        # 制作合适的cross_attn_mask
        cross_attn_mask = None 
        if num_dn_queries > 0 :  
            cross_attn_mask = torch.zeros(( num_q , 2 * num_q),
                                                dtype=torch.bool,
                                                device=query.device) 
            cross_attn_mask[ :num_dn_queries , :num_dn_queries ] = dn_mask_only
            cross_attn_mask[ :num_dn_queries , num_q : num_q  + num_dn_queries  ] = dn_mask_only
            # 设置 prime-dn(vis) 不可见
            blind = torch.ones((num_matching_queries,num_dn_queries),
                            dtype=torch.bool,
                            device=query.device) 
            cross_attn_mask[num_dn_queries: , : num_dn_queries] = blind
            cross_attn_mask[num_dn_queries: , num_q :  num_q  +  num_dn_queries] = blind
        # --------------------------------
        # print(query.shape , query_pos.shape if query_pos is not None else None , self_attn_mask.shape if self_attn_mask is not None else None)
        # exit()
        query = self.self_attn(
            query=query,
            key=query,
            value=query,
            query_pos=query_pos,
            key_pos=query_pos,
            attn_mask=self_attn_mask,
            **kwargs)
        query = self.norms[0](query)
        query = self.cross_attn(
            query=query,
            key=value,
            value=value,
            query_pos=query_pos,
            key_pos=key_pos,
            attn_mask=cross_attn_mask,
            key_padding_mask=key_padding_mask,
            **kwargs)
        query = self.norms[1](query)
        query = self.ffn(query) + query
        query = self.norms[2](query)

        return query


class RGBT_DinoTransformerDecoder(DinoTransformerDecoder):
    """Transformer decoder of DINO."""

    def _init_layers(self) -> None:
        """Initialize decoder layers."""
        super()._init_layers()
        self.ref_point_head = MLP(self.embed_dims * 2, self.embed_dims,
                                  self.embed_dims, 2)
        self.norm = nn.LayerNorm(self.embed_dims)
        self.layers = ModuleList([
            RGBT_DeformableDetrTransformerDecoderLayer(**self.layer_cfg)
            for _ in range(self.num_layers)
        ])
        
        # recover 
        self.fusion_norm = nn.LayerNorm(self.embed_dims)
        self.fusion_ref_point_head = MLP(self.embed_dims * 2, self.embed_dims,
                                  self.embed_dims, 2)
        self.fusion_layers = ModuleList([
            RGBT_FusionDecoderLayer(**self.layer_cfg)
            for _ in range(self.num_layers)
        ])
        # recover 
        # no place holder
    
    
    
    
    # recover
    def forward(self, 
                query: Tensor, 
                value: Tensor, 
                key_padding_mask: Tensor,
                reference_points: Tensor,
                spatial_shapes: Tensor, 
                level_start_index: Tensor,
                valid_ratios: Tensor, 
                reg_branches: nn.ModuleList,
                # extra info 
                self_attn_mask: Tensor,
                modality_keep : bool = True ,
                fusion_query : Tensor = None , 
                fusion_reference_points : Tensor = None , 
                fusion_reg_branches : nn.ModuleList = None ,
                dn_mask_only : Tensor = None , 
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
        
        if modality_keep : 
            bs , num_q , dim = fusion_query.shape
            half_valid_ratios = valid_ratios[:bs,:,:]
            intermediate = []
            intermediate_reference_points = [reference_points]
            fusion_intermediate = []
            fusion_intermediate_reference_points = [fusion_reference_points]
            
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


                if fusion_reference_points.shape[-1] == 4:
                    fusion_reference_points_input = \
                        fusion_reference_points[:, :, None] * torch.cat(
                            [half_valid_ratios, half_valid_ratios], -1)[:, None]
                else:
                    assert fusion_reference_points.shape[-1] == 2
                    fusion_reference_points_input = \
                        fusion_reference_points[:, :, None] * half_valid_ratios[:, None]
                fusion_query_sine_embed = coordinate_to_encoding(
                    fusion_reference_points_input[:, :, 0, :])
                fusion_query_pos = self.fusion_ref_point_head(fusion_query_sine_embed)
                # print(fusion_query_pos.shape,fusion_reference_points.shape,half_valid_ratios.shape,fusion_query_sine_embed.shape,fusion_reference_points_input.shape)
                # exit()
                # ----

                query = layer(
                    query,
                    query_pos=query_pos,
                    value=value,
                    key_padding_mask=key_padding_mask,
                    self_attn_mask=self_attn_mask,
                    spatial_shapes=spatial_shapes,
                    level_start_index=level_start_index,
                    valid_ratios=valid_ratios,
                    reference_points=reference_points_input,
                    **kwargs)
                
                fusion_query = self.fusion_layers[lid](
                    query = fusion_query,
                    query_pos = fusion_query_pos,
                    value = query, # 2bs,num_q,dim
                    key_pos = query_pos.view(bs,2*num_q,dim),
                    key_padding_mask = key_padding_mask,
                    self_attn_mask = self_attn_mask,
                    dn_mask_only = dn_mask_only , 
                )

                if reg_branches is not None :
                    tmp = reg_branches[lid](query)
                    assert reference_points.shape[-1] == 4
                    new_reference_points = tmp + inverse_sigmoid(
                        reference_points, eps=1e-3)
                    new_reference_points = new_reference_points.sigmoid()
                    reference_points = new_reference_points.detach()
                    
                    # ---------------
          
                    tmp = fusion_reg_branches[lid](fusion_query)
                    assert fusion_reference_points.shape[-1] == 4
                    fusion_new_reference_points = tmp + inverse_sigmoid(
                        fusion_reference_points, eps=1e-3)
                    fusion_new_reference_points = fusion_new_reference_points.sigmoid()
                    fusion_reference_points = fusion_new_reference_points.detach()
                

                # 返回中间结果
                if self.return_intermediate:
                    intermediate.append(self.norm(query))
                    intermediate_reference_points.append(new_reference_points)
                    # --------------------------------------------
                    fusion_intermediate.append(self.fusion_norm(fusion_query))
                    fusion_intermediate_reference_points.append(fusion_new_reference_points)
                    
                    

            if self.return_intermediate:
                return torch.stack(intermediate), torch.stack(intermediate_reference_points) ,  torch.stack(fusion_intermediate), torch.stack(fusion_intermediate_reference_points) 

            return query, reference_points , fusion_query , fusion_reference_points  
        else :  # 单模态 仅适应于推理阶段  
            intermediate = []
            intermediate_reference_points = [reference_points]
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

                query = layer(
                    query,
                    query_pos=query_pos,
                    value=value,
                    key_padding_mask=key_padding_mask,
                    self_attn_mask=self_attn_mask,
                    spatial_shapes=spatial_shapes,
                    level_start_index=level_start_index,
                    valid_ratios=valid_ratios,
                    reference_points=reference_points_input,
                    **kwargs)

                if reg_branches is not None:
                    tmp = reg_branches[lid](query)
                    assert reference_points.shape[-1] == 4
                    new_reference_points = tmp + inverse_sigmoid(
                        reference_points, eps=1e-3)
                    new_reference_points = new_reference_points.sigmoid()
                    reference_points = new_reference_points.detach()

                if self.return_intermediate:
                    intermediate.append(self.norm(query))
                    intermediate_reference_points.append(new_reference_points)
                    # NOTE this is for the "Look Forward Twice" module,
                    # in the DeformDETR, reference_points was appended.

            if self.return_intermediate:
                return torch.stack(intermediate), torch.stack(intermediate_reference_points) , None , None 

            return query, reference_points , None , None 
    # recover
    
    # place holder
    # def forward(self, 
    #             query: Tensor, 
    #             value: Tensor, 
    #             key_padding_mask: Tensor,
    #             reference_points: Tensor,
    #             spatial_shapes: Tensor, 
    #             level_start_index: Tensor,
    #             valid_ratios: Tensor, 
    #             reg_branches: nn.ModuleList,
    #             # extra info 
    #             self_attn_mask: Tensor,
    #             **kwargs) -> Tuple[Tensor]:
    #     """Forward function of Transformer decoder.

    #     Args:
    #         query (Tensor): The input query, has shape (num_queries, bs, dim).
    #         value (Tensor): The input values, has shape (num_value, bs, dim).
    #         key_padding_mask (Tensor): The `key_padding_mask` of `self_attn`
    #             input. ByteTensor, has shape (num_queries, bs).
    #         self_attn_mask (Tensor): The attention mask to prevent information
    #             leakage from different denoising groups and matching parts, has
    #             shape (num_queries_total, num_queries_total). It is `None` when
    #             `self.training` is `False`.
    #         reference_points (Tensor): The initial reference, has shape
    #             (bs, num_queries, 4) with the last dimension arranged as
    #             (cx, cy, w, h).
    #         spatial_shapes (Tensor): Spatial shapes of features in all levels,
    #             has shape (num_levels, 2), last dimension represents (h, w).
    #         level_start_index (Tensor): The start index of each level.
    #             A tensor has shape (num_levels, ) and can be represented
    #             as [0, h_0*w_0, h_0*w_0+h_1*w_1, ...].
    #         valid_ratios (Tensor): The ratios of the valid width and the valid
    #             height relative to the width and the height of features in all
    #             levels, has shape (bs, num_levels, 2).
    #         reg_branches: (obj:`nn.ModuleList`): Used for refining the
    #             regression results.

    #     Returns:
    #         tuple[Tensor]: Output queries and references of Transformer
    #             decoder

    #         - query (Tensor): Output embeddings of the last decoder, has
    #           shape (num_queries, bs, embed_dims) when `return_intermediate`
    #           is `False`. Otherwise, Intermediate output embeddings of all
    #           decoder layers, has shape (num_decoder_layers, num_queries, bs,
    #           embed_dims).
    #         - reference_points (Tensor): The reference of the last decoder
    #           layer, has shape (bs, num_queries, 4)  when `return_intermediate`
    #           is `False`. Otherwise, Intermediate references of all decoder
    #           layers, has shape (num_decoder_layers, bs, num_queries, 4). The
    #           coordinates are arranged as (cx, cy, w, h)
    #     """
    #     intermediate = []
    #     intermediate_reference_points = [reference_points]
    #     for lid, layer in enumerate(self.layers):
    #         if reference_points.shape[-1] == 4:
    #             reference_points_input = \
    #                 reference_points[:, :, None] * torch.cat(
    #                     [valid_ratios, valid_ratios], -1)[:, None]
    #         else:
    #             assert reference_points.shape[-1] == 2
    #             reference_points_input = \
    #                 reference_points[:, :, None] * valid_ratios[:, None]

    #         query_sine_embed = coordinate_to_encoding(
    #             reference_points_input[:, :, 0, :])
    #         query_pos = self.ref_point_head(query_sine_embed)

    #         query = layer(
    #             query,
    #             query_pos=query_pos,
    #             value=value,
    #             key_padding_mask=key_padding_mask,
    #             self_attn_mask=self_attn_mask,
    #             spatial_shapes=spatial_shapes,
    #             level_start_index=level_start_index,
    #             valid_ratios=valid_ratios,
    #             reference_points=reference_points_input,
    #             **kwargs)

    #         if reg_branches is not None:
    #             tmp = reg_branches[lid](query)
    #             assert reference_points.shape[-1] == 4
    #             new_reference_points = tmp + inverse_sigmoid(
    #                 reference_points, eps=1e-3)
    #             new_reference_points = new_reference_points.sigmoid()
    #             reference_points = new_reference_points.detach()

    #         if self.return_intermediate:
    #             intermediate.append(self.norm(query))
    #             intermediate_reference_points.append(new_reference_points)
    #             # NOTE this is for the "Look Forward Twice" module,
    #             # in the DeformDETR, reference_points was appended.

    #     if self.return_intermediate:
    #         return torch.stack(intermediate), torch.stack(intermediate_reference_points) 

    #     return query, reference_points 
    # place holder
# ------------------------------------ 工具类  don't modifiy ---------------------
class FeedForward(nn.Module):   # 不含残差 需要手动残差
    def __init__(
        self,
        embed_dims: int,
        feedforward_channels: int,
        ffn_drop : float = 0.0 , 
        bias = False , 
    ):
        super().__init__()


        self.embed_dims = embed_dims
        self.feedforward_channels = feedforward_channels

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
            embed_dims,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # B S D
        x1 = self.w1(x.view_as(x))
        x3 = self.w3(x.view_as(x))
        output = self.w2(F.silu(x1) * x3)
        return output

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

