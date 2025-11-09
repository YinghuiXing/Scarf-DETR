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
from mmdet.models.layers import (DetrTransformerEncoderLayer ,
                                DetrTransformerDecoderLayer)


USE_SWIGLU = True

class SlideWindowEncoderLayer(DetrTransformerEncoderLayer):
    """Encoder layer of Deformable DETR."""

    def _init_layers(self) -> None:
        """Initialize self_attn, ffn, and norms."""
        self.self_attn = MultiScaleDeformableAttention(**self.self_attn_cfg)
        self.embed_dims = self.self_attn.embed_dims
        self.ffn = FeedForward(**self.ffn_cfg)  if USE_SWIGLU else FFN(**self.ffn_cfg)
        norms_list = [
            build_norm_layer(self.norm_cfg, self.embed_dims)[1]
            for _ in range(2)
        ]
        self.norms = ModuleList(norms_list)
        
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
        query = self.self_attn(
            query=query,
            key=query,
            value=query,
            query_pos=query_pos,
            key_pos=query_pos,
            key_padding_mask=key_padding_mask,
            **kwargs)
        query = self.norms[0](query)
        query = self.ffn(query,identity=query)
        query = self.norms[1](query)

        return query

class SlideWindowEncoder(DeformableDetrTransformerEncoder):
    
    def _init_layers(self) -> None:
        """Initialize encoder layers."""
        self.layers = ModuleList([
            SlideWindowEncoderLayer(**self.layer_cfg)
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
    
    # 检查完毕 没有发现问题
    def forward(self, 
                query: Tensor, 
                query_pos: Tensor,
                key_padding_mask: Tensor, 
                spatial_shapes: Tensor,
                level_start_index: Tensor, 
                valid_ratios: Tensor,
                **kwargs) -> Tensor:
        
        bs_total, len_all, dim = query.shape # [2 * bs, tot_len , dim]  前bs是vis特征  后bs是ir特征
        bs = bs_total // 2 # 原始单模态batch size，例如 1
        
        # 1. 拆分 Vis 和 IR 模态特征和条件
        MV = query[:bs] # [bs, tot_len, dim]
        MI = query[bs:] # [bs, tot_len, dim]
        
        MVP = query_pos[:bs]
        MIP = query_pos[bs:]
        
        MVR = valid_ratios[:bs]
        MIR = valid_ratios[bs:]


        # --- 强制数值稳定：避免 valid_ratios 为 0 或 非有限数导致后续除零/Inf ---
        # MVR = MVR.to(dtype=torch.float32, device=query.device)
        # MIR = MIR.to(dtype=torch.float32, device=query.device)
        # # replace non-finite and clamp to reasonable range
        # MVR[~torch.isfinite(MVR)] = 1e-6
        # MIR[~torch.isfinite(MIR)] = 1e-6
        # MVR = MVR.clamp(min=1e-6, max=1.0)
        # MIR = MIR.clamp(min=1e-6, max=1.0)

        MVK = key_padding_mask[:bs] if key_padding_mask is not None else None
        MIK = key_padding_mask[bs:] if key_padding_mask is not None else None
        
        # 尺度的原始索引 S2, S3, S4, S5 对应索引 0, 1, 2, 3
        s_lengths = spatial_shapes.prod(dim=-1).tolist()
        s2_len, s3_len, s4_len, s5_len = s_lengths # 正确 已验证
        
        # 关键索引点定义
        s2_start = level_start_index[0].item() # 0
        s3_start = level_start_index[1].item() # S2_len
        s4_start = level_start_index[2].item() # S2_len + S3_len
        s5_start = level_start_index[3].item() # S2_len + S3_len + S4_len
        s5_end = s5_start + s5_len # 正确 已验证
        # ----------------------------------------------------------------------
        # 第一层: 处理 VS2 (idx 0), VS3 (idx 1), IS2 (idx 0), IS3 (idx 1)
        # ----------------------------------------------------------------------
        lvl1_idx = [0, 1] 
        # S2+S3 的特征长度
        s3_query_end = s4_start 
        
        # 1.1 提取原始特征和位置编码 (S2+S3)
        lvl1_MV = MV[:, s2_start:s3_query_end, :] 
        lvl1_MI = MI[:, s2_start:s3_query_end, :] 
        lvl1_MVP = MVP[:, s2_start:s3_query_end, :]
        lvl1_MIP = MIP[:, s2_start:s3_query_end, :]

        # 1.2 跨模态拼接
        layer1_query = torch.cat([lvl1_MV, lvl1_MI], dim=1)  # 特征 [VS2,VS3,IS2,IS3]
        layer1_query_pos = torch.cat([lvl1_MVP, lvl1_MIP], dim=1)  # 位置编码 [VS2,VS3,IS2,IS3]

        # 1.3 准备 DAttention 条件 (4个尺度)
        lvl1_spatial_shapes = torch.cat([spatial_shapes[lvl1_idx], 
                                         spatial_shapes[lvl1_idx]], dim=0)  # 正确 已检查
        lvl1_level_start_index = torch.cat([torch.tensor([0], 
                                            device=query.device, 
                                            dtype=torch.long), 
                                            lvl1_spatial_shapes[:-1]
                                            .prod(dim=-1)
                                            .cumsum(dim=0)]) # 正确 已检查
        
        layer1_valid_ratios = torch.cat(
            [MVR[:, lvl1_idx], MIR[:, lvl1_idx]],
            dim=1).float().clamp(min=1e-6)  # 正确 已检查

        
        layer1_reference_points = self.get_encoder_reference_points(
            lvl1_spatial_shapes, 
            layer1_valid_ratios,
            device=query.device)   # bs, 2*(sum_{0}^{4}(hw)), 4 ,2 

        layer1_key_padding_mask = torch.cat(
            [MVK[:, s2_start:s3_query_end], MIK[:, s2_start:s3_query_end]], 
            dim=1) if MVK is not None else None  # 一般情况下都是None

        # 1.4 执行 Layer 1
        layer1_query = self.layers[0](
            query=layer1_query, 
            query_pos=layer1_query_pos, 
            key_padding_mask=layer1_key_padding_mask,
            spatial_shapes=lvl1_spatial_shapes, 
            level_start_index=lvl1_level_start_index,
            valid_ratios=layer1_valid_ratios, 
            reference_points=layer1_reference_points, 
            **kwargs)
            
        # 1.5 分离 Layer 1 结果 (S2+S3)
        out1_MV_S2S3 , out1_MI_S2S3 =  torch.chunk(layer1_query,2,dim=1) 
        
        # 1.6 提取 S3 输出，供 Layer 2 使用
        MV_S3_L1_out = out1_MV_S2S3[:, s2_len:s2_len+s3_len, :] # (bs, S3_len, dim)
        MI_S3_L1_out = out1_MI_S2S3[:, s2_len:s2_len+s3_len, :] # (bs, S3_len, dim)
        

        # ----------------------------------------------------------------------
        # 第二层: 处理 VS3 (idx 1), VS4 (idx 2), IS3 (idx 1), IS4 (idx 2)
        # ----------------------------------------------------------------------
        lvl2_idx = [1, 2] 
        s4_query_end = s5_start # S3+S4 的特征长度
        
        # 2.1 提取 S3 (使用 L1 交互后的结果) 和 S4 (使用原始特征)
        # S4 特征: MV/MI 的原始 S4 部分
        lvl2_MV_S4 = MV[:, s4_start:s4_query_end, :] # (bs, S4_len, dim)
        lvl2_MI_S4 = MI[:, s4_start:s4_query_end, :] # (bs, S4_len, dim)
        
        # 2.2 提取位置编码 (S3+S4)
        lvl2_MVP_S3S4 = MVP[:, s3_start:s4_query_end, :] # (bs, S3+S4, dim)
        lvl2_MIP_S3S4 = MIP[:, s3_start:s4_query_end, :] # 检查无误

        # 2.3 跨模态拼接 (S3_L1_out + S4_orig) * 2
        layer2_MV_S3S4 = torch.cat([MV_S3_L1_out, lvl2_MV_S4], dim=1)
        layer2_MI_S3S4 = torch.cat([MI_S3_L1_out, lvl2_MI_S4], dim=1)
        
        layer2_query = torch.cat([layer2_MV_S3S4, layer2_MI_S3S4], dim=1) # [bs, (S3+S4)*2, dim]  检查无误
        layer2_query_pos = torch.cat([lvl2_MVP_S3S4, lvl2_MIP_S3S4], dim=1) # PosEnc 不变

        # 2.4 准备 DAttention 条件 (4个尺度: VS3, VS4, IS3, IS4)
        lvl2_spatial_shapes = torch.cat(
            [spatial_shapes[lvl2_idx], spatial_shapes[lvl2_idx]], dim=0) # (4, 2)  正确检查无误
        lvl2_level_start_index = torch.cat(
            [torch.tensor([0], device=query.device, dtype=torch.long), 
             lvl2_spatial_shapes[:-1].prod(dim=-1).cumsum(dim=0)])  # 正确 检查无误
        
  
        layer2_valid_ratios = torch.cat(
            [MVR[:, lvl2_idx], MIR[:, lvl2_idx]], 
            dim=1).float().clamp(min=1e-6)
        
        layer2_reference_points = self.get_encoder_reference_points(
            lvl2_spatial_shapes, 
            layer2_valid_ratios, 
            device=query.device)
        
        # 一般key mask都是None
        lvl2_MVK_S3S4 = MVK[:, s3_start:s4_query_end] if MVK is not None else None
        lvl2_MIK_S3S4 = MIK[:, s3_start:s4_query_end] if MIK is not None else None
        layer2_key_padding_mask = torch.cat(
            [lvl2_MVK_S3S4, lvl2_MIK_S3S4], dim=1) if MVK is not None else None
            
        # 2.5 执行 Layer 2
        layer2_query = self.layers[1](
            query=layer2_query, 
            query_pos=layer2_query_pos, 
            key_padding_mask=layer2_key_padding_mask,
            spatial_shapes=lvl2_spatial_shapes, 
            level_start_index=lvl2_level_start_index,
            valid_ratios=layer2_valid_ratios, 
            reference_points=layer2_reference_points, 
            **kwargs)
            
        # 2.6 分离 Layer 2 结果 (S3+S4)
        out2_MV_S3S4 , out2_MI_S3S4 = torch.chunk(layer2_query,2,dim=1)
        
        # 2.7 提取 S4 输出，供 Layer 3 使用
        MV_S4_L2_out = out2_MV_S3S4[:, s3_len:s3_len+s4_len, :] # (bs, S4_len, dim)
        MI_S4_L2_out = out2_MI_S3S4[:, s3_len:s3_len+s4_len, :] # (bs, S4_len, dim)


        # ----------------------------------------------------------------------
        # 第三层: 处理 VS4 (idx 2), VS5 (idx 3), IS4 (idx 2), IS5 (idx 3)
        # ----------------------------------------------------------------------
        lvl3_idx = [2, 3] 
        s5_query_end = s5_end # S4+S5 的特征长度
        
        # 3.1 提取 S4 (使用 L2 交互后的结果) 和 S5 (使用原始特征)
        # S5 特征: MV/MI 的原始 S5 部分
        lvl3_MV_S5 = MV[:, s5_start:s5_query_end, :] # (bs, S5_len, dim)
        lvl3_MI_S5 = MI[:, s5_start:s5_query_end, :] # (bs, S5_len, dim)
        
        # 3.2 提取位置编码 (S4+S5)
        lvl3_MVP_S4S5 = MVP[:, s4_start:s5_query_end, :] # (bs, S4+S5, dim)
        lvl3_MIP_S4S5 = MIP[:, s4_start:s5_query_end, :]

        # 3.3 跨模态拼接 (S4_L2_out + S5_orig) * 2
        layer3_MV_S4S5 = torch.cat([MV_S4_L2_out, lvl3_MV_S5], dim=1)
        layer3_MI_S4S5 = torch.cat([MI_S4_L2_out, lvl3_MI_S5], dim=1)

        layer3_query = torch.cat([layer3_MV_S4S5, layer3_MI_S4S5], dim=1)  # 检查无误
        layer3_query_pos = torch.cat([lvl3_MVP_S4S5, lvl3_MIP_S4S5], dim=1) # PosEnc 不变

        
        # 3.4 准备 DAttention 条件 (4个尺度: VS4, VS5, IS4, IS5)
        lvl3_spatial_shapes = torch.cat(
            [spatial_shapes[lvl3_idx], spatial_shapes[lvl3_idx]], 
            dim=0) # (4, 2)  检查无误
        
        lvl3_level_start_index = torch.cat(
            [torch.tensor([0], device=query.device, dtype=torch.long), 
             lvl3_spatial_shapes[:-1].prod(dim=-1).cumsum(dim=0)])  # 检查无误
        
 
        
        layer3_valid_ratios = torch.cat([MVR[:, lvl3_idx], MIR[:, lvl3_idx]], dim=1).float().clamp(min=1e-6)
        
        layer3_reference_points = self.get_encoder_reference_points(
            lvl3_spatial_shapes, 
            layer3_valid_ratios, 
            device=query.device)
        
        # 一般key mask都是None
        lvl3_MVK_S4S5 = MVK[:, s4_start:s5_query_end] if MVK is not None else None
        lvl3_MIK_S4S5 = MIK[:, s4_start:s5_query_end] if MIK is not None else None
        layer3_key_padding_mask = torch.cat(
            [lvl3_MVK_S4S5, lvl3_MIK_S4S5], dim=1) if MVK is not None else None

        # 3.5 执行 Layer 3
        layer3_query = self.layers[2](
            query=layer3_query, 
            query_pos=layer3_query_pos, 
            key_padding_mask=layer3_key_padding_mask,
            spatial_shapes=lvl3_spatial_shapes, 
            level_start_index=lvl3_level_start_index,
            valid_ratios=layer3_valid_ratios, 
            reference_points=layer3_reference_points, 
        **kwargs)
            
        # 3.6 分离 Layer 3 结果 (S4+S5)
        out3_MV_S4S5 , out3_MI_S4S5 = torch.chunk(layer3_query,2,dim=1)
        
        # ----------------------------------------------------------------------
        # 4. 整合输出：覆盖重叠尺度，拼接非重叠尺度
        # ----------------------------------------------------------------------
        
        # 4.1. Vis 模态的最终特征
        
        # S2: Layer 1 的 S2 部分 (只经过 Layer 1)
        MV_S2_out = out1_MV_S2S3[:, :s2_len, :]
        
        # S3: Layer 2 的 S3 部分 (迭代更新，使用L2结果覆盖L1)
        MV_S3_out = out2_MV_S3S4[:, :s3_len, :] 
        
        # S4: Layer 3 的 S4 部分 (迭代更新，使用L3结果覆盖L2)
        MV_S4_out = out3_MV_S4S5[:, :s4_len, :] 
        
        # S5: Layer 3 的 S5 部分 (只经过 Layer 3)
        MV_S5_out = out3_MV_S4S5[:, s4_len:, :]
        
        # 4.2. IR 模态的最终特征 (同理)
        MI_S2_out = out1_MI_S2S3[:, :s2_len, :]
        MI_S3_out = out2_MI_S3S4[:, :s3_len, :] 
        MI_S4_out = out3_MI_S4S5[:, :s4_len, :] 
        MI_S5_out = out3_MI_S4S5[:, s4_len:, :]

        # 4.3. 最终拼接回 (bs, len_all, dim) 的结构
        final_MV = torch.cat([MV_S2_out, MV_S3_out, MV_S4_out, MV_S5_out], dim=1)
        final_MI = torch.cat([MI_S2_out, MI_S3_out, MI_S4_out, MI_S5_out], dim=1)

        # 4.4. 最终输出：再次拼接回 (bs, 2 * len_all, dim)  注意这里相比输入，形状有所改变  final_query可以被视为融合query
        final_query = torch.cat([final_MV, final_MI], dim=1) # [bs,sum[S2_hw,S3_hw,S4_hw,S5_hw,S2_hw,S3_hw,S4_hw,S5_hw], dim]
        
        return final_query
    
    @staticmethod
    def get_encoder_reference_points(
            spatial_shapes: Tensor, valid_ratios: Tensor,
            device: Union[torch.device, str]) -> Tensor:
        """Get the reference points used in encoder.

        Args:
            spatial_shapes (Tensor): Spatial shapes of features in all levels,
                has shape (num_levels, 2), last dimension represents (h, w).
            valid_ratios (Tensor): The ratios of the valid width and the valid
                height relative to the width and the height of features in all
                levels, has shape (bs, num_levels, 2).
            device (obj:`device` or str): The device acquired by the
                `reference_points`.

        Returns:
            Tensor: Reference points used in decoder, has shape (bs, length,
            num_levels, 2).
        """
        
        # valid_ratios = valid_ratios.clone().to(dtype=torch.float32, device=device)
        # valid_ratios[~torch.isfinite(valid_ratios)] = 1e-6
        # valid_ratios = valid_ratios.clamp(min=1e-6, max=1.0)
        
        reference_points_list = []
        for lvl, (H, W) in enumerate(spatial_shapes):
            ref_y, ref_x = torch.meshgrid(
                torch.linspace(
                    0.5, H - 0.5, H, dtype=torch.float32, device=device),
                torch.linspace(
                    0.5, W - 0.5, W, dtype=torch.float32, device=device))
            ref_y = ref_y.reshape(-1)[None] / (
                valid_ratios[:, None, lvl, 1] * H)
            ref_x = ref_x.reshape(-1)[None] / (
                valid_ratios[:, None, lvl, 0] * W)
            # ref_y = ref_y.reshape(-1)[None] / (valid_ratios[:, None, lvl, 1] * float(H))
            # ref_x = ref_x.reshape(-1)[None] / (valid_ratios[:, None, lvl, 0] * float(W))
            
            ref = torch.stack((ref_x, ref_y), -1)
            reference_points_list.append(ref)
        reference_points = torch.cat(reference_points_list, 1)
        # [bs, sum(hw), num_level, 2]
        reference_points = reference_points[:, :, None] * valid_ratios[:, None]
        return reference_points


class QIM(BaseModule) :
    
    def __init__(self,
                 self_attn_cfg: OptConfigType = dict(
                     embed_dims=256,
                     num_heads=8,
                     dropout=0.0,
                     batch_first=True),
                 ffn_cfg: OptConfigType = dict(
                     embed_dims=256,
                     feedforward_channels=2048,
                     ffn_drop=0.,
                 ),
                 norm_cfg: OptConfigType = dict(type='LN'),
                 init_cfg: OptConfigType = None) -> None:

        super().__init__(init_cfg=init_cfg)

        self.self_attn_cfg = self_attn_cfg
        self.cross_attn_cfg = self_attn_cfg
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
        """Initialize self_attn, cross-attn, ffn, and norms."""
        self.cross_attn = MultiheadAttention(**self.self_attn_cfg)  # fusion query 访问单模 query
        self.self_attn = MultiheadAttention(**self.self_attn_cfg)  # 自注意力完成去重
        self.embed_dims = self.self_attn.embed_dims
        self.ffn = FeedForward(**self.ffn_cfg) if USE_SWIGLU else FFN(**self.ffn_cfg)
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
        
        # print("query" , query.shape\
        #      , "value" , value.shape\
        #     # , "query_pos" , query_pos.shape\
        #     # , "key_pos" , key_pos.shape
        #     , "cross_attn_mask" , cross_attn_mask.shape if cross_attn_mask is not None else None\
        #     , "self_attn_mask" , self_attn_mask.shape if self_attn_mask is not None else None\
        #     , "key_padding_mask" , key_padding_mask.shape if key_padding_mask is not None else None\
        #         )
        dn_mask_only = cross_attn_mask
        bs , num_q , dim = value.shape  # 此处 num_q 是 vis query + ir query 总数
        num_q = num_q // 2 # num_q折半 得到一份query数量
        num_dn_queries = dn_mask_only.shape[0]  if dn_mask_only is not None else 0 
        num_matching_queries = num_q - num_dn_queries
        # 制作合适的cross_attn_mask
        cross_attn_mask = None 
        if num_dn_queries > 0 :  
            cross_attn_mask = torch.zeros(( num_q , 
                                           2 * num_q),
                                            dtype=torch.bool,
                                            device=query.device) 
            # 设置mask专属
            cross_attn_mask[ :num_dn_queries , :num_dn_queries ] = dn_mask_only
            cross_attn_mask[ :num_dn_queries , num_q : num_q  + num_dn_queries  ] = dn_mask_only
            # 设置 prime-dn(vis) 不可见
            blind = torch.ones((num_matching_queries,num_dn_queries),
                            dtype=torch.bool,
                            device=query.device) 
            cross_attn_mask[num_dn_queries: , : num_dn_queries] = blind
            cross_attn_mask[num_dn_queries: , num_q :  num_q  +  num_dn_queries] = blind
        query = self.cross_attn(  
            query=query,  # fusion query
            key=value,    # [vis_query, ir_query] 
            value=value,  # [vis_query, ir_query] 
            query_pos=query_pos, # fusion query pos 
            key_pos=key_pos,
            attn_mask=cross_attn_mask,  # 防止dn泄露
            key_padding_mask=key_padding_mask,  # 一般都是None
            **kwargs)
        query = self.norms[0](query)
        query = self.self_attn(
            query=query,
            key=query, # self attn 
            value=query,  # self attn 
            query_pos=query_pos,  # fusion query pos 
            key_pos=query_pos,  # fusion query pos
            attn_mask=self_attn_mask, # fusion dn mask 
            **kwargs)
        query = self.norms[1](query)
        
        query = self.ffn(query,identity=query)
        query = self.norms[2](query)

        return query


# -----------------------------------------------------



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
                            cls_name='MultiModalCrossDeformableAttention')
    def forward(self,
                query: torch.Tensor,
                # key: Optional[torch.Tensor] = None,
                value: Optional[torch.Tensor] = None,
                identity: Optional[torch.Tensor] = None,
                query_pos: Optional[torch.Tensor] = None,
                key_padding_mask: Optional[torch.Tensor] = None,
                reference_points: Optional[torch.Tensor] = None,
                spatial_shapes: Optional[torch.Tensor] = None,
                level_start_index: Optional[torch.Tensor] = None,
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



# 单模态分支解码层   与传统的区别在于替换了FFN为SwiGLU FFN
class RGBT_DeformableDetrTransformerDecoderLayer(DetrTransformerDecoderLayer):
    """Decoder layer of Deformable DETR."""
    
    
    def _init_layers(self) -> None:
        """Initialize self_attn, cross-attn, ffn, and norms."""
        self.self_attn = MultiheadAttention(**self.self_attn_cfg)
        self.cross_attn = MultiScaleDeformableAttention(**self.cross_attn_cfg)
        self.embed_dims = self.self_attn.embed_dims
        self.ffn = FeedForward(**self.ffn_cfg) if USE_SWIGLU  else  FFN(**self.ffn_cfg)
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
        query = self.ffn(query,identity=query)
        query = self.norms[2](query)

        return query


# 融合解码层  与传统的区别在于使用 SwiGLU FFN 和 多模态交叉注意力
class RGBT_FusionDecoderLayer(BaseModule):
    def __init__(self,
                self_attn_cfg: OptConfigType = dict(
                     embed_dims=256,
                     num_heads=8,
                     dropout=0.0,
                     batch_first=True),
                multimodal_cross_attn_cfg: OptConfigType = dict(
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
        self.multimodal_cross_attn_cfg = multimodal_cross_attn_cfg
        if 'batch_first' not in self.self_attn_cfg:
            self.self_attn_cfg['batch_first'] = True
        else:
            assert self.self_attn_cfg['batch_first'] is True, 'First \
            dimension of all DETRs in mmdet is `batch`, \
            please set `batch_first` flag.'

        if 'batch_first' not in self.multimodal_cross_attn_cfg:
            self.multimodal_cross_attn_cfg['batch_first'] = True
        else:
            assert self.multimodal_cross_attn_cfg['batch_first'] is True, 'First \
            dimension of all DETRs in mmdet is `batch`, \
            please set `batch_first` flag.'

        self.ffn_cfg = ffn_cfg
        self.norm_cfg = norm_cfg
        self._init_layers()
        
        
    """Decoder layer of Deformable DETR."""
    def _init_layers(self) -> None:
        """Initialize self-attention, FFN, and normalization."""
        self.self_attn = MultiheadAttention(**self.self_attn_cfg)
        self.cross_attn = MultiModalCrossDeformableAttention(**self.multimodal_cross_attn_cfg)
        self.embed_dims = self.self_attn.embed_dims
        self.ffn = FeedForward(**self.ffn_cfg)  if USE_SWIGLU else  FFN(**self.ffn_cfg)
        norms_list = [
            build_norm_layer(self.norm_cfg, self.embed_dims)[1]
            for _ in range(3) 
        ]
        self.norms = ModuleList(norms_list)


    def forward(self,
                query: Tensor,
                query_pos: Tensor = None,
                key_pos: Tensor = None,
                memory : Tensor = None ,
                self_attn_mask: Tensor = None,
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
            query=query, # fusion query [bs,num_queries,dim]
            key=query, # fusion query 
            value=query, # fusion query 
            query_pos=query_pos,  #  [bs,num_queries,dim]
            key_pos=query_pos,  # 自注意 keypos 就是 query_pos 
            attn_mask=self_attn_mask,  # fusion_dn_mask 防止泄露信息
            **kwargs)
        query = self.norms[0](query)

        # print("sub check" , kwargs.keys())
        # for k , v in kwargs.items():
        #     print(f"{k} : {v.shape} ")
        # print(memory.shape)
        # exit()
        query = self.cross_attn(
            query=query,  # fusion query  [bs,num_queries,dim]
            value=memory,  # enhance memory [bs,sum(v_lvl0hw,...v_lvl3hw,i_lvl0hw,...,ilvl3hw),dim]
            query_pos=query_pos, # [bs,num_queries,dim]
            key_pos=key_pos,  # 这个应该没啥用
            attn_mask=None,
            key_padding_mask=key_padding_mask,
            **kwargs)
        # print("ok")
        # exit()
        query = self.norms[1](query)
        query = self.ffn(query,identity=query)
        query = self.norms[2](query)

        return query


class RGBT_DinoTransformerDecoder(DinoTransformerDecoder):
    
    
    
    """Transformer decoder of DINO."""
    def _init_layers(self) -> None:
        """Initialize decoder layers."""
        self.N = 2 
        
        self.aux_encoder = self.layer_cfg.pop('aux_encoder', None)
        self.layers = ModuleList([
            RGBT_DeformableDetrTransformerDecoderLayer(**self.layer_cfg)
            for _ in range(self.num_layers)
        ])
        self.embed_dims = self.layers[0].embed_dims
        # 单模态分支定义
        self.ref_point_head = MLP(self.embed_dims * 2, self.embed_dims,
                                  self.embed_dims, 2)
        self.norm = nn.LayerNorm(self.embed_dims)
        
        # 单模态分支定义完毕
        

        # QIM的定义
        qim_cfg = copy.deepcopy(self.layer_cfg)
        qim_cfg.pop('cross_attn_cfg')
        self.qim = QIM(**qim_cfg) 
        multimodal_cross_attn_cfg = copy.deepcopy(self.layer_cfg["cross_attn_cfg"])
        multimodal_cross_attn_cfg.update( dict( num_levels = 8 ))
        self.layer_cfg['multimodal_cross_attn_cfg'] = multimodal_cross_attn_cfg
        self.fusion_norm = nn.LayerNorm(self.embed_dims)
        self.fusion_ref_point_head = MLP(self.embed_dims * 2, self.embed_dims,
                                  self.embed_dims, 2)
        self.layer_cfg.pop("cross_attn_cfg")
        self.fusion_layers = ModuleList([
            RGBT_FusionDecoderLayer(**self.layer_cfg)
            for _ in range(self.num_layers-self.N)
        ])
        # 双模融合分支定义完成

    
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
                fusion_query : Tensor = None , 
                enhance_value : Tensor = None , 
                fusion_spatial_shapes: Tensor = None ,
                fusion_level_start_index: Tensor = None , 
                fusion_valid_ratios: Tensor = None , 
                fusion_reference_points : Tensor = None , 
                fusion_reg_branches : nn.ModuleList = None ,
                fusion_dn_mask : Tensor = None , 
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
            
            if self.training :   # 双模 && 训练
                intermediate = []
                intermediate_reference_points = [reference_points.clone()]
                reference_points = reference_points.detach()
                fusion_init = None 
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


                    # 单模分支
                    query = layer(
                        query,  # [2bs,num_query,dim] 
                        query_pos=query_pos,  # [2bs,num_query,dim]
                        value=value,  # [2bs, num_feats , dim ]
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

                    if lid == self.N - 1 :
                        fusion_init = self.norm(query) # 保存单模态分支的中间结果 用于融合分支的初始query输入
    
                # 单模态分支结束解码
                ############ 
                # print("checkpoint1 : ok")
                bs , num_q , dim = query.shape
                bs = bs // 2 
                fusion_init = fusion_init.view( bs , -1 , dim ) # [bs,len_vis_query + len_ir_query ,dim]
                fusion_intermediate_reference_points = [fusion_reference_points.clone()]
                fusion_reference_points = fusion_reference_points.detach() 
                # fusion query先通过单模query完成初始化
                fusion_query = self.qim( 
                    query = fusion_query ,  
                    value = fusion_init.detach() ,  # 切断单模的梯度流动 避免伤到单模的性能
                    self_attn_mask = fusion_dn_mask ,  # fusion_query保持dn不泄露
                    cross_attn_mask = dn_mask_only , # 负责构造真正使用的cross attn mask
                )  # 融合分支的初始query输入
                fusion_intermediate = [fusion_query]
                # TODO 补充对应的参考点
                tmp = fusion_reg_branches[-2](fusion_query)  # reg[-1]用来初始化最初参考点
                assert fusion_reference_points.shape[-1] == 4
                fusion_new_reference_points = tmp + inverse_sigmoid(
                    fusion_reference_points, eps=1e-3)
                fusion_new_reference_points = fusion_new_reference_points.sigmoid()
                fusion_reference_points = fusion_new_reference_points.detach()
                fusion_intermediate_reference_points.append(fusion_new_reference_points) 
                
                for lid, layer in enumerate(self.fusion_layers):
                    
                    if fusion_reference_points.shape[-1] == 4:
                        fusion_reference_points_input = \
                            fusion_reference_points[:, :, None] * torch.cat(
                                [fusion_valid_ratios, fusion_valid_ratios], -1)[:, None]
                    else:
                        assert fusion_reference_points.shape[-1] == 2
                        fusion_reference_points_input = \
                            fusion_reference_points[:, :, None] * fusion_valid_ratios[:, None]
                    fusion_query_sine_embed = coordinate_to_encoding(
                        fusion_reference_points_input[:, :, 0, :])
                    fusion_query_pos = self.fusion_ref_point_head(fusion_query_sine_embed)
     
                    fusion_query = layer(
                        query = fusion_query,
                        # fusion query self attn 
                        query_pos = fusion_query_pos,
                        key_pos = fusion_query_pos,
                        self_attn_mask = fusion_dn_mask,  # 防止dn信息泄露
                        # cross att 
                        memory = enhance_value , # [bs,sum(v_lvl0hw...v_lvl3hw, i_lvl0hw, ... i_lvl3hw) , dim]
                        spatial_shapes=fusion_spatial_shapes,  # [8,2]
                        level_start_index=fusion_level_start_index, # (8,)
                        valid_ratios=fusion_valid_ratios,  # (bs, 8 , 2)
                        reference_points=fusion_reference_points_input,  # (bs,sum(v_lvl0hw...v_lvl3hw, i_lvl0hw, ... i_lvl3hw) , 4]
                        key_padding_mask = key_padding_mask,
                        **kwargs
                    )
                    
                    if fusion_reg_branches is not None :
                        tmp = fusion_reg_branches[lid](fusion_query)
                        assert fusion_reference_points.shape[-1] == 4
                        fusion_new_reference_points = tmp + inverse_sigmoid(
                            fusion_reference_points, eps=1e-3)
                        fusion_new_reference_points = fusion_new_reference_points.sigmoid()
                        fusion_reference_points = fusion_new_reference_points.detach()
                    
                    # 返回中间结果
                    if self.return_intermediate:
                        fusion_intermediate.append(self.fusion_norm(fusion_query))
                        fusion_intermediate_reference_points.append(fusion_new_reference_points)  # 中间结果都是在计算图中的
                ##############################################
                if self.return_intermediate:
                    return torch.stack(intermediate), torch.stack(intermediate_reference_points) ,  torch.stack(fusion_intermediate), torch.stack(fusion_intermediate_reference_points) 

                return query, reference_points , fusion_query , fusion_reference_points  # 这基本上用不到
            
            else : # 双模 && 推理 
                
                intermediate = []
                intermediate_reference_points = [reference_points.clone()]
                reference_points = reference_points.detach()
                fusion_init = None 
                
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
                        intermediate_reference_points.append(new_reference_points)  # 仅压缩不分离计算图

                    if self.N - 1 == lid :
                        fusion_init = self.norm(query) # 保存单模态分支的中间结果 用于融合分支的初始query输入
                        break 
                ############ 
                # print("checkpoint1 : ok")
                # 修改value形状
                bs , num_q , dim = query.shape
                bs = bs // 2 
                fusion_init = fusion_init.view( bs , -1 , dim )
                
                fusion_intermediate_reference_points = [fusion_reference_points.clone()]
                fusion_reference_points = fusion_reference_points.detach()
                # fusion query先通过单模query完成初始化
                fusion_query = self.qim( 
                    query = fusion_query , 
                    value = fusion_init.detach() ,  # 切断单模的梯度流动 避免伤到单模的性能
                    self_attn_mask = None,  # 没有dn 不怕泄露
                    cross_attn_mask =  None ,  # 没有dn 不怕泄露
                )  # 融合分支的初始query输入
                fusion_intermediate = [fusion_query]
                
                # ---------
                # TODO 补充对应的参考点
                tmp = fusion_reg_branches[-2](fusion_query)  # reg[-1]用来初始化最初参考点
                assert fusion_reference_points.shape[-1] == 4
                fusion_new_reference_points = tmp + inverse_sigmoid(
                    fusion_reference_points, eps=1e-3)
                fusion_new_reference_points = fusion_new_reference_points.sigmoid()
                fusion_reference_points = fusion_new_reference_points.detach()
                fusion_intermediate_reference_points.append(fusion_new_reference_points) 
                # ---------- 
                for lid, layer in enumerate(self.fusion_layers):
                    
                    if fusion_reference_points.shape[-1] == 4:
                        fusion_reference_points_input = \
                            fusion_reference_points[:, :, None] * torch.cat(
                                [fusion_valid_ratios, fusion_valid_ratios], -1)[:, None]
                    else:
                        assert fusion_reference_points.shape[-1] == 2
                        fusion_reference_points_input = \
                            fusion_reference_points[:, :, None] * fusion_valid_ratios[:, None]
                            
                    
                    fusion_query_sine_embed = coordinate_to_encoding(
                        fusion_reference_points_input[:, :, 0, :])
                    fusion_query_pos = self.fusion_ref_point_head(fusion_query_sine_embed)


                    fusion_query = layer(
                        query = fusion_query,
                        # fusion query self attn 
                        query_pos = fusion_query_pos,
                        self_attn_mask = None, # 推理阶段没有dn 不怕信息泄露
                        # cross att 
                        memory = enhance_value ,  # [bs,sum(v_lvl0hw,...,v_lvl3hw,i_lvl0hw,...,i_lvl3hw),dim]
                        spatial_shapes=fusion_spatial_shapes,  # [8,2]
                        level_start_index=fusion_level_start_index,  # [8,]
                        valid_ratios=fusion_valid_ratios,  # [bs,8,2]
                        reference_points=fusion_reference_points_input,  # [bs,sum(v_lvl0hw,...,v_lvl3hw,i_lvl0hw,...,i_lvl3hw),4]
                        # 
                        key_padding_mask = key_padding_mask,
                        **kwargs
                    )

  
                    if fusion_reg_branches is not None :
                        tmp = fusion_reg_branches[lid](fusion_query)
                        assert fusion_reference_points.shape[-1] == 4
                        fusion_new_reference_points = tmp + inverse_sigmoid(
                            fusion_reference_points, eps=1e-3)
                        fusion_new_reference_points = fusion_new_reference_points.sigmoid()  # 压缩
                        fusion_reference_points = fusion_new_reference_points.detach()  # 下一次迭代使用
                    
                    # 返回中间结果
                    if self.return_intermediate:
                        fusion_intermediate.append(self.fusion_norm(fusion_query))
                        fusion_intermediate_reference_points.append(fusion_new_reference_points)  
                        
                ##############################################
                if self.return_intermediate:
                    return torch.stack(intermediate), torch.stack(intermediate_reference_points) ,  torch.stack(fusion_intermediate), torch.stack(fusion_intermediate_reference_points) 

                return query, reference_points , fusion_query , fusion_reference_points 
             
        else :  # 单模态 仅适应于推理阶段  
            intermediate = []
            intermediate_reference_points = [reference_points.clone()]
            reference_points = reference_points.detach()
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
        
    
# ------------------------------------ 工具类  don't modifiy ---------------------
class FeedForward(nn.Module):   
    def __init__(
        self,
        embed_dims: int,
        feedforward_channels: int,
        ffn_drop : float = 0.0 , 
        bias : bool = True , 
        add_identity : bool = True , 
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
        self.add_identity = add_identity
        self.reset_parameters()

    def forward(self, x: torch.Tensor , identity: torch.Tensor) -> torch.Tensor:
        # B S D
        x1 = self.w1(x.view_as(x))
        x3 = self.w3(x.view_as(x))
        output = self.w2(F.silu(x1) * x3)
        if not self.add_identity :
            if identity is not None : 
                raise RuntimeError("current FFN doesn't accept identity, because the add_identity is Fasle") 
            return output
        if self.add_identity and identity is None :
            identity = x 
        return output + identity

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

