import math
from pickle import NONE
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






# -----------------------------------------------------


class RGBT_DeformableDetrTransformerEncoder(DeformableDetrTransformerEncoder):
    """Transformer encoder of Deformable DETR."""

    def forward(self, query: Tensor, query_pos: Tensor,
                key_padding_mask: Tensor, spatial_shapes: Tensor,
                level_start_index: Tensor, valid_ratios: Tensor,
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
        inter_query = []
        reference_points = self.get_encoder_reference_points(
            spatial_shapes, valid_ratios, device=query.device)
        for layer in self.layers:
            query = layer(
                query=query,
                query_pos=query_pos,
                key_padding_mask=key_padding_mask,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                reference_points=reference_points,
                **kwargs)
            inter_query.append(query)
        return query , inter_query
        # return query 









# -----------------------------------------------------


class MultiModalCrossDeformableAttention(BaseModule):  # for decoder
    """
    Args:
        embed_dims (int): The embedding dimension of Attention.
            Default: 256.
        num_heads (int): Parallel attention heads. Default: 8.
        num_levels (int): The number of feature map used in
            Attention. Default: 4.
        num_points (int): The number of sampling points for
            each query in each head. Default: 4.
        im2col_step (int): The step used in image_to_column.
            Default: 64.
        dropout (float): A Dropout layer on `inp_identity`.
            Default: 0.1.
        batch_first (bool): Key, Query and Value are shape of
            (batch, n, embed_dim)
            or (n, batch, embed_dim). Default to False.
        norm_cfg (dict): Config dict for normalization layer.
            Default: None.
        init_cfg (obj:`mmcv.ConfigDict`): The Config for initialization.
            Default: None.
        value_proj_ratio (float): The expansion ratio of value_proj.
            Default: 1.0.
    """

    def __init__(self,
                 embed_dims: int = 256,
                 num_heads: int = 8,
                 num_levels: int = 8,  # vis的多尺度和ir的多尺度
                 num_points: int = 4,
                 im2col_step: int = 64,
                 dropout: float = 0.1,
                 batch_first: bool = False,
                 norm_cfg: Optional[dict] = None,
                 init_cfg: Optional[mmengine.ConfigDict] = None,
                 value_proj_ratio: float = 1.0):
        super().__init__(init_cfg)
        if embed_dims % num_heads != 0:
            raise ValueError(f'embed_dims must be divisible by num_heads, '
                             f'but got {embed_dims} and {num_heads}')
        dim_per_head = embed_dims // num_heads
        self.norm_cfg = norm_cfg
        self.dropout = nn.Dropout(dropout)
        self.batch_first = batch_first

        # you'd better set dim_per_head to a power of 2
        # which is more efficient in the CUDA implementation
        def _is_power_of_2(n):
            if (not isinstance(n, int)) or (n < 0):
                raise ValueError(
                    'invalid input for _is_power_of_2: {} (type: {})'.format(
                        n, type(n)))
            return (n & (n - 1) == 0) and n != 0

        if not _is_power_of_2(dim_per_head):
            warnings.warn(
                "You'd better set embed_dims in "
                'MultiScaleDeformAttention to make '
                'the dimension of each attention head a power of 2 '
                'which is more efficient in our CUDA implementation.')

        self.im2col_step = im2col_step
        self.embed_dims = embed_dims
        self.num_levels = num_levels
        self.num_heads = num_heads
        self.num_points = num_points

        value_proj_size = int(embed_dims * value_proj_ratio)
        

        self.sampling_offsets = nn.Linear(
            embed_dims,
            num_heads * num_levels * num_points  *  2,  
        )
        self.attention_weights = nn.Linear(
            embed_dims,
            num_heads * num_levels * num_points , 
        )

        self.value_proj = nn.Linear(embed_dims, value_proj_size)
        self.output_proj = nn.Linear(value_proj_size, embed_dims)


        self.init_weights()
        
    def init_weights(self) -> None:
        """Default initialization for Parameters of Module."""
        constant_init(self.sampling_offsets, 0.)
        device = next(self.parameters()).device
        thetas = torch.arange(
            self.num_heads, dtype=torch.float32,
            device=device) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init /
                     grid_init.abs().max(-1, keepdim=True)[0]).view(
                         self.num_heads, 1, 1,
                         2).repeat(1, self.num_levels , self.num_points, 1) # 其中8表示输出尺度 前4个给q_v使用;后4个给q_t使用
        for i in range(self.num_points):
            grid_init[:, :, i, :] *= i + 1

        self.sampling_offsets.bias.data = grid_init.view(-1)
        constant_init(self.attention_weights, val=0., bias=0.)
        xavier_init(self.value_proj, distribution='uniform', bias=0.)
        xavier_init(self.output_proj, distribution='uniform', bias=0.)
        self._is_init = True

    @no_type_check
    @deprecated_api_warning({'residual': 'identity'},
                            cls_name='MultiScaleDeformableAttention')
    def forward(self,
                query: torch.Tensor,
                key: Optional[torch.Tensor] = None,
                value: Optional[torch.Tensor] = None,
                identity: Optional[torch.Tensor] = None,
                query_pos: Optional[torch.Tensor] = None,
                key_padding_mask: Optional[torch.Tensor] = None,
                reference_points: Optional[torch.Tensor] = None,
                spatial_shapes: Optional[torch.Tensor] = None,
                level_start_index: Optional[torch.Tensor] = None,
                modality_keep : bool  = True ,
                **kwargs) -> torch.Tensor:
        """Forward Function of MultiScaleDeformAttention.

        Args:
            query (torch.Tensor): Query of Transformer with shape
                (num_query, bs, embed_dims).
            key (torch.Tensor): The key tensor with shape
                `(num_key, bs, embed_dims)`.
            value (torch.Tensor): The value tensor with shape
                `(num_key, bs, embed_dims)`.
            identity (torch.Tensor): The tensor used for addition, with the
                same shape as `query`. Default None. If None,
                `query` will be used.
            query_pos (torch.Tensor): The positional encoding for `query`.
                Default: None.
            key_padding_mask (torch.Tensor): ByteTensor for `query`, with
                shape [bs, num_key].
            reference_points (torch.Tensor):  The normalized reference
                points with shape (bs, num_query, num_levels, 2),
                all elements is range in [0, 1], top-left (0,0),
                bottom-right (1, 1), including padding area.
                or (N, Length_{query}, num_levels, 4), add
                additional two dimensions is (w, h) to
                form reference boxes.
            spatial_shapes (torch.Tensor): Spatial shape of features in
                different levels. With shape (num_levels, 2),
                last dimension represents (h, w).
            level_start_index (torch.Tensor): The start index of each level.
                A tensor has shape ``(num_levels, )`` and can be represented
                as [0, h_0*w_0, h_0*w_0+h_1*w_1, ...].

        Returns:
            torch.Tensor: forwarded results with shape
            [num_query, bs, embed_dims].
        """

        if value is None:
            raise RuntimeError("MultiModalCrossDeformableAttention for cross attention. The value should not be None.")

        if identity is None:
            identity = query
        if query_pos is not None:
            query = query + query_pos
        if not self.batch_first:
            # change to (bs, num_query ,embed_dims)
            query = query.permute(1, 0, 2)
            value = value.permute(1, 0, 2)

        bs, num_query, _ = query.shape
        bs, num_value, _ = value.shape
        assert (spatial_shapes[:, 0] * spatial_shapes[:, 1]).sum() == num_value

        value = self.value_proj(value)
        if key_padding_mask is not None:
            value = value.masked_fill(key_padding_mask[..., None], 0.0)
        value = value.view(bs, num_value, self.num_heads, -1)
     
                
        sampling_offsets = self.sampling_offsets(query).view(
            bs, num_query , self.num_heads, self.num_levels , self.num_points, 2)
        attention_weights = self.attention_weights(query).view(
            bs, num_query , self.num_heads, self.num_levels * self.num_points) 
        attention_weights = attention_weights.softmax(-1) 
        attention_weights = attention_weights.view(bs, num_query,
                                                self.num_heads,
                                                self.num_levels,
                                                self.num_points)
        
        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.stack(
                [spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
            sampling_locations = reference_points[:, :, None, :, None, :] \
                + sampling_offsets \
                / offset_normalizer[None, None, None, :, None, :]
        elif reference_points.shape[-1] == 4:
            sampling_locations = reference_points[:, :, None, :, None, :2] \
                + sampling_offsets / self.num_points \
                * reference_points[:, :, None, :, None, 2:] \
                * 0.5
        else:
            raise ValueError(
                f'Last dim of reference_points must be'
                f' 2 or 4, but get {reference_points.shape[-1]} instead.')
        
        # print(f"value : {value.shape} , spatial_shapes: {spatial_shapes.shape} , sampling locations shape :{sampling_locations.shape} , attention_weights shape : {attention_weights.shape}")
        # exit()
        if ((IS_CUDA_AVAILABLE and value.is_cuda)
                or (IS_MLU_AVAILABLE and value.is_mlu)
                or (IS_NPU_AVAILABLE and value.device.type == 'npu')):
            output = MultiScaleDeformableAttnFunction.apply(
                value, spatial_shapes, level_start_index, sampling_locations,
                attention_weights, self.im2col_step)
        else:
            output = multi_scale_deformable_attn_pytorch(
                value, spatial_shapes, sampling_locations, attention_weights)

        output = self.output_proj(output)

        if not self.batch_first:
            # (num_query, bs ,embed_dims)
            output = output.permute(1, 0, 2)

        return self.dropout(output) + identity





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
class RGBT_FusionDecoderLayer(BaseModule):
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
                 cross_attn_feat_cfg: OptConfigType = dict(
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
        self.cross_attn_feat_cfg = cross_attn_feat_cfg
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
        
        
    """Decoder layer of Deformable DETR."""
    def _init_layers(self) -> None:
        """Initialize self-attention, FFN, and normalization."""
        self.self_attn = MultiheadAttention(**self.self_attn_cfg)
        
        self.cross_attn_query = MultiheadAttention(**self.self_attn_cfg) # modify
        self.cross_attn_feat = MultiModalCrossDeformableAttention(**self.cross_attn_feat_cfg)
        self.embed_dims = self.self_attn.embed_dims
        self.ffn = FeedForward(**self.ffn_cfg)
        norms_list = [
            build_norm_layer(self.norm_cfg, self.embed_dims)[1]
            for _ in range(4) # modify
        ]
        self.norms = ModuleList(norms_list)


    def forward(self,
                query: Tensor,
                query_pos: Tensor = None,
                key: Tensor = None,
                key_pos: Tensor = None,
                modality_query : Tensor = None,
                modality_query_pos : Tensor = None, 
                memory : Tensor = None ,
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
        bs , num_q , dim = modality_query.shape
        num_q = num_q // 2 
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

        # 制作合适的cross_attn_mask

        # --------------------------------
        # exit()
        query = self.cross_attn_query(
            query=query,
            query_pos=query_pos,
            key=modality_query,
            key_pos=modality_query_pos,
            value=modality_query,
            attn_mask=cross_attn_mask,
            key_padding_mask=key_padding_mask,
            **kwargs)
        query = self.norms[0](query)
        
        query = self.self_attn(
            query=query,
            key=query,
            value=query,
            query_pos=query_pos,
            key_pos=key_pos,
            attn_mask=self_attn_mask,
            **kwargs)
        query = self.norms[1](query)

        

        # print("sub check" , kwargs.keys())
        # for k , v in kwargs.items():
        #     print(f"{k} : {v.shape} ")
        # print(memory.shape)
        # print(reference_points.shape)
        # exit()
        query = self.cross_attn_feat(
            query=query,
            value=memory,
            query_pos=query_pos,
            key_pos=key_pos,
            attn_mask=None,
            key_padding_mask=key_padding_mask,
            **kwargs)
        # print("ok")
        # exit()
        query = self.norms[2](query)
        query = self.ffn(query) + query
        query = self.norms[3](query)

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
        
        # cross_attn_feat_cfg = copy.deepcopy(self.layer_cfg["cross_attn_cfg"])
        # cross_attn_feat_cfg.update( dict( num_levels = 8 ))
        # self.layer_cfg['cross_attn_feat_cfg'] = cross_attn_feat_cfg
                                         
        
        # recover 
        # self.fusion_norm = nn.LayerNorm(self.embed_dims)
        # self.fusion_ref_point_head = MLP(self.embed_dims * 2, self.embed_dims,
        #                           self.embed_dims, 2)
        # self.fusion_layers = ModuleList([
        #     RGBT_FusionDecoderLayer(**self.layer_cfg)
        #     for _ in range(self.num_layers//6)
        # ])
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
                # fusion cross attention
                # fusion_query : Tensor = None , 
                # fusion_spatial_shapes: Tensor = None ,
                # fusion_level_start_index: Tensor = None , 
                # fusion_valid_ratios: Tensor = None , 
                # fusion_reference_points : Tensor = None , 
                # fusion_reg_branches : nn.ModuleList = None ,
                # dn_mask_only : Tensor = None , 
                # inter_memory : List[Tensor] = None , 
                # 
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


                # if fusion_reference_points.shape[-1] == 4:
                #     fusion_reference_points_input = \
                #         fusion_reference_points[:, :, None] * torch.cat(
                #             [half_valid_ratios, half_valid_ratios], -1)[:, None]
                # else:
                #     assert fusion_reference_points.shape[-1] == 2
                #     fusion_reference_points_input = \
                #         fusion_reference_points[:, :, None] * half_valid_ratios[:, None]
                # fusion_query_sine_embed = coordinate_to_encoding(
                #     fusion_reference_points_input[:, :, 0, :])
                # fusion_query_pos = self.fusion_ref_point_head(fusion_query_sine_embed)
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
                
                
                # fusion_query = self.fusion_layers[lid](
                #     query = fusion_query,
                #     query_pos = fusion_query_pos,
                #     modaity_query = query , 
                #     memory = value, 
                #     key_pos = query_pos.view(bs,2*num_q,dim),
                #     key_padding_mask = key_padding_mask,
                #     self_attn_mask = self_attn_mask,
                #     dn_mask_only = dn_mask_only , 
                # )

                if reg_branches is not None :
                    tmp = reg_branches[lid](query)
                    assert reference_points.shape[-1] == 4
                    new_reference_points = tmp + inverse_sigmoid(
                        reference_points, eps=1e-3)
                    new_reference_points = new_reference_points.sigmoid()
                    reference_points = new_reference_points.detach()
                    
                    # ---------------
          
                    # tmp = fusion_reg_branches[lid](fusion_query)
                    # assert fusion_reference_points.shape[-1] == 4
                    # fusion_new_reference_points = tmp + inverse_sigmoid(
                    #     fusion_reference_points, eps=1e-3)
                    # fusion_new_reference_points = fusion_new_reference_points.sigmoid()
                    # fusion_reference_points = fusion_new_reference_points.detach()
                

                # 返回中间结果
                if self.return_intermediate:
                    intermediate.append(self.norm(query))
                    intermediate_reference_points.append(new_reference_points)
                    # --------------------------------------------
                    # fusion_intermediate.append(self.fusion_norm(fusion_query))
                    # fusion_intermediate_reference_points.append(fusion_new_reference_points)
            if self.return_intermediate:
                return torch.stack(intermediate), torch.stack(intermediate_reference_points) 
            return query, reference_points 
            
            ############ 
            # print("checkpoint1 : ok")
            # 修改value形状
            # bs , num_q , dim = query.shape
            # bs = bs // 2 
            # modality_query = query.view( bs , 2 * num_q , dim )
            # value = value.view( bs , -1 , dim )
            # # for i in range(len(inter_memory)):
            # #     inter_memory[i] = inter_memory[i].view( bs , -1 , dim )
            # fusion_intermediate = []
            # fusion_intermediate_reference_points = [fusion_reference_points]
            # for lid, layer in enumerate(self.fusion_layers):
                
            #     if fusion_reference_points.shape[-1] == 4:
            #         fusion_reference_points_input = \
            #             fusion_reference_points[:, :, None] * torch.cat(
            #                 [fusion_valid_ratios, fusion_valid_ratios], -1)[:, None]
            #     else:
            #         assert fusion_reference_points.shape[-1] == 2
            #         fusion_reference_points_input = \
            #             fusion_reference_points[:, :, None] * fusion_valid_ratios[:, None]
            #     fusion_query_sine_embed = coordinate_to_encoding(
            #         fusion_reference_points_input[:, :, 0, :])
            #     fusion_query_pos = self.fusion_ref_point_head(fusion_query_sine_embed)
            #     # print(fusion_query_pos.shape,fusion_reference_points.shape,half_valid_ratios.shape,fusion_query_sine_embed.shape,fusion_reference_points_input.shape)
            #     # exit()
            #     # ----

            #     # print("checkpoint2 : ok")
            #     # print("sub check" , \
            #     #     fusion_query.shape, \
            #     #     fusion_reference_points_input.shape,\
            #     #     fusion_query_pos.shape , \
            #     #     value.shape , \
            #     #     key_padding_mask.shape if key_padding_mask is not None else None , \
            #     #     fusion_query_pos.shape ,\
            #     #     query_pos.view(bs,2*num_q,dim).shape ,
            #     #     dn_mask_only.shape if dn_mask_only is not None else None  )
            #     # exit()
            #     fusion_query = layer(
            #         query = fusion_query,
            #         # self attn 
            #         query_pos = fusion_query_pos,
            #         key_pos = fusion_query_pos,
            #         self_attn_mask = self_attn_mask,
            #         # cross attn query 
            #         modality_query = modality_query , # 此时query是两个模态的query
            #         modality_query_pos = query_pos.view(bs,2*num_q,dim),
            #         dn_mask_only = dn_mask_only , 
            #         # cross att feats
            #         # memory = inter_memory[lid], 
            #         memory = value ,
            #         spatial_shapes=fusion_spatial_shapes,
            #         level_start_index=fusion_level_start_index,
            #         valid_ratios=fusion_valid_ratios,
            #         reference_points=fusion_reference_points_input,
            #         # 
            #         key_padding_mask = key_padding_mask,
                    
            #         **kwargs
            #     )

            #     # print("checkpoint3:ok")
            #     # exit()
            #     if fusion_reg_branches is not None :
            #         tmp = fusion_reg_branches[lid](fusion_query)
            #         assert fusion_reference_points.shape[-1] == 4
            #         fusion_new_reference_points = tmp + inverse_sigmoid(
            #             fusion_reference_points, eps=1e-3)
            #         fusion_new_reference_points = fusion_new_reference_points.sigmoid()
            #         fusion_reference_points = fusion_new_reference_points.detach()
                

            #     # 返回中间结果
            #     if self.return_intermediate:
            #         fusion_intermediate.append(self.fusion_norm(fusion_query))
            #         fusion_intermediate_reference_points.append(fusion_new_reference_points)
                    
            ###############################################
            # if self.return_intermediate:
            #     return torch.stack(intermediate), torch.stack(intermediate_reference_points) ,  torch.stack(fusion_intermediate), torch.stack(fusion_intermediate_reference_points) 

            # return query, reference_points , fusion_query , fusion_reference_points  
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

