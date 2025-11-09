# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Tuple, Union,Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import build_norm_layer
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from torch import Tensor
from mmdet.registry import MODELS
from mmdet.utils import OptConfigType, OptMultiConfig
import numpy as np
from mmcv.cnn.bricks.transformer import FFN , MultiheadAttention
from mmdet.models.layers import  SinePositionalEncoding   
from mmcv.ops import MultiScaleDeformableAttention , MultiScaleDeformableAttnFunction
from mmengine.logging import MMLogger
from mmengine.runner.checkpoint import CheckpointLoader , load_state_dict
from collections import OrderedDict
from mmengine.model import ModuleList
from .probe import log_stats
from fairscale.nn.checkpoint import checkpoint_wrapper

@MODELS.register_module()
class RGBT_Scarf(BaseModule):
    def __init__(
        self,
        in_channels: List[int],
        out_channels: int,
        num_heads : List[int] = [3,6,12,24] , 
        num_fusion : List[int] = [1,1,2,3] , 
        num_cp : List[int] = [1,2,2,2] , 
        out_scales : int = 4 , 
        conv_cfg: OptConfigType = None,
        bias: Union[bool, str] = 'auto',
        norm_cfg :OptConfigType = dict(type='GN', num_groups=32),
        act_cfg: OptConfigType = dict(type='ReLU'),
        init_cfg: OptMultiConfig = dict(
            type='Xavier', layer='Conv2d', distribution='uniform'),
        pretrained : OptMultiConfig = None , 
        )-> None:
        
        super().__init__(init_cfg=init_cfg)
        assert isinstance(in_channels, list)
        self.pretrained = pretrained 
        
        
        self.in_channels = in_channels
        self.num_fusion = num_fusion
        self.out_channels = out_channels
        
        # 在这里对四层lvl实现对应的FusionLayer
        self.level_embed = nn.ParameterList(
            nn.Parameter(torch.Tensor(1, in_channel)) for in_channel in in_channels
        )
        # 在这里对四层lvl实现对应的FusionLayer
        temperatures = [20,20,20,20]
        self.positional_encoding = nn.ModuleList(
            SinePositionalEncoding(
                num_feats= in_channel // 2,
                temperature = temperatures[i] ,
                normalize=True
            )  
            for i , in_channel in enumerate(in_channels)
        )
        
        
        self.fusion_layers = nn.ModuleList()  
        for lvl , in_channel in enumerate(in_channels):
            fusion_layer = nn.ModuleList()
            for _ in range(self.num_fusion[lvl]) :
                layer_cfg=dict(
                    with_two_ffns = False , 
                    attn_cfg=dict(
                        embed_dims=in_channel, 
                        num_levels=2,
                        num_heads = num_heads[lvl],
                        num_points = 4 , 
                        dropout=0.0,
                    ),  
                    ffn_cfg=dict(
                        dim=in_channel, 
                        hidden_dim=int(in_channel * 4) , 
                        bias = False , 
                    ),
                ) 
                fusion_layer.append(DeformableAttnBlock(**layer_cfg))
            for i in range(num_cp[lvl]):
                fusion_layer[i] = checkpoint_wrapper(fusion_layer[i]) 
            self.fusion_layers.append(fusion_layer) 
        
        # 维度投射层
        self.convs = nn.ModuleList()
        kernel_size = 1
        for i , in_channel in enumerate(in_channels):  # channel mapper
            # 导入权重的时候注意注释掉
            # if i < 2 : 
            #     kernel_size = 3 
            # else :
            #     kernel_size = 1 
            self.convs.append(
                ConvModule(
                    2 * in_channel,
                    out_channels,
                    kernel_size,
                    padding=(kernel_size - 1) // 2,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg,
                    bias=bias))
        
        # 额外尺度的生成
        self.extra_convs = None
        self.extra_convs = nn.ModuleList()
        for i in range(len(in_channels), out_scales):
            if i == len(in_channels):
                in_channel = in_channels[-1]
            else:
                in_channel = out_channels
            self.extra_convs.append(
                ConvModule(
                    out_channels,
                    out_channels,
                    3,
                    stride=2,
                    padding=1,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg,
                    bias=bias))
            
        

    def init_weights(self):
        logger = MMLogger.get_current_instance()
        if self.pretrained is None:
            logger.warn(f'No pre-trained weights for '
                        f'{self.__class__.__name__}, '
                        f'training start from scratch')
        else:
            if self.pretrained['type'] != 'Pretrained' :
                return 
            ckpt = CheckpointLoader.load_checkpoint(
                self.pretrained.checkpoint, logger=logger, map_location='cpu')
            if 'state_dict' in ckpt:
                _state_dict = ckpt['state_dict']
            elif 'model' in ckpt:
                _state_dict = ckpt['model']
            else:
                _state_dict = ckpt

            state_dict = OrderedDict()
            # print("before" ,  self.convs[0].conv.weight)
            for k, v in _state_dict.items():  # 导入coco权重的时候需要调整  注意一下
                if k.startswith('neck.') :
                    k = k[5:]
                    if k.startswith('convs') and k.endswith('conv.weight'):  # 只有convs需要复制一份
                        state_dict[k] = v.repeat(1,2,1,1) 
                    elif k.startswith('extra') and ( k.endswith('conv.weight') or  k.endswith('gn.weight'))  :
                        cur_weight_param = v.size(0)
                        cur_model_param = self.in_channels[-1] 
                        state_dict[k] = v.repeat(cur_model_param//cur_weight_param,1,1,1)
                    else :
                        state_dict[k] = v
            load_state_dict(self,state_dict,False,logger='current')
            # print("after" , self.convs[0].conv.weight)
            # exit()
            

    def forward(self, inputs: List[Tuple[Tensor]]) -> Tuple[Tensor]:   
        """Forward function."""
 
        keep = False
        bs = inputs[0][0].shape[0]  # bs是用户在数据集cfg中设置的batchsize

        lvl_shapes = []
        lvl_pos_embeds = []
        if len(inputs) == 2 :  # 说明传递过来的是[[rgb的四个阶段特征], [t的四个阶段特征]] 
            keep = True 
            tmp = []
            for lvl , (rgb_feature, t_feature) in enumerate(zip(inputs[0], inputs[1])):
                _ , c , h , w = rgb_feature.shape
                lvl_shapes.append([h,w])  # 两个模态形状一致
                # 处理PE
                pos_embed = self.positional_encoding[lvl](mask=None, input=rgb_feature).view( bs , c , -1).permute(0, 2, 1) 
                pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)   # bs , lvl_h * lvl_w , lvl_c  自动广播
                lvl_pos_embeds.append(pos_embed)   # bs_dim , lvl_h* lvl_w , lvl_c
                # 处理完毕
                rgb_feature = rgb_feature.view(-1,c,h*w).permute(0, 2, 1).contiguous()   # bs, h*w , c
                t_feature = t_feature.view(-1,c,h*w).permute(0,2,1).contiguous() # bs, h*w , c
                tmp.append(torch.cat([rgb_feature,t_feature],dim=1)) # bs,h*w+h*w,c 
            inputs = tmp # [[bs, h*w+h*w , c],[bs, h*w+h*w , c],[bs, h*w+h*w , c],[bs, h*w+h*w , c]]
        else : 
            inputs = inputs[0]
            for lvl, x_feature in enumerate(inputs) :
                _ , c , h , w = x_feature.shape
                lvl_shapes.append([h,w])  # 两个模态形状一致
                # 处理PE
                pos_embed = self.positional_encoding[lvl](mask=None, input=x_feature).view( bs , c , -1).permute(0, 2, 1) 
                pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)   # bs , lvl_h * lvl_w , lvl_c  自动广播
                lvl_pos_embeds.append(pos_embed)   # bs , lvl_h * lvl_w , lvl_c
                # 处理完毕
                x_feature = x_feature.view(-1,c,h*w).permute(0, 2, 1).contiguous()   # bs, h*w , c
                inputs[lvl] = x_feature  # bs, h*w , c
            # inputs : [[bs, h*w , c],[bs, h*w , c],[bs, h*w , c],[bs, h*w , c]]
        
        # 这里获得的sin-cos PE都是对单张图片的PE  每一个形状是bs , lvl_h* lvl_w , lvl_c
    
       
        
        if keep :  
            for lvl in range(len(inputs)) :
                
                spatial_shapes = torch.tensor([lvl_shapes[lvl],lvl_shapes[lvl]] , device=inputs[lvl].device)  # shape转tensor  spatial_shapes不体现bs 形状是2,2: 2代表2个尺度 2代表hw
                level_start_index = torch.tensor([0,lvl_shapes[lvl][0]*lvl_shapes[lvl][1]] , device=inputs[lvl].device)  # 两个起点
                valid_ratios = torch.ones(bs,2,2 , device=inputs[lvl].device)  # 2尺度全部有效  这个体现bs  注意是2bs,随着q
                reference_points = get_encoder_reference_points(spatial_shapes, valid_ratios, device=inputs[lvl].device)   # bs,h*w,2,2, 这是根据spatial得到的事实上因为
                for layer in range(self.num_fusion[lvl]):  # 自注意与交叉混合
                    inputs[lvl] = self.fusion_layers[lvl][layer](
                        query=inputs[lvl],  # bs, h*w + h*w , c
                        value=inputs[lvl],  # bs, h*w + h*w , c
                        query_pos= torch.cat([lvl_pos_embeds[lvl],lvl_pos_embeds[lvl]],dim=1),
                        spatial_shapes=spatial_shapes, # 2(lvl),2(h,w)
                        level_start_index=level_start_index, # [0,h*w]
                        reference_points=reference_points,  # 指的query的参考点
                        modality_keep = keep , 
                    ) 
                
                q1 , q2 = torch.chunk(inputs[lvl],2,dim=1) # bs,h*w,d
                q1 = q1.permute(0,2,1).reshape(bs,self.in_channels[lvl],lvl_shapes[lvl][0],lvl_shapes[lvl][1]).contiguous()
                q2 = q2.permute(0,2,1).reshape(bs,self.in_channels[lvl],lvl_shapes[lvl][0],lvl_shapes[lvl][1]).contiguous()
                # 将inputs形状转成2D
                inputs[lvl] = torch.cat([q1,q2],dim=1) # bs,2d,h,w

        else : 
            
            for lvl in range(len(inputs)) :
 
                spatial_shapes = torch.tensor([lvl_shapes[lvl],lvl_shapes[lvl]] , device=inputs[lvl].device)  # shape转tensor  spatial_shapes不体现bs 形状是2,2: 2代表2个尺度 2代表hw
                level_start_index = torch.tensor([0,lvl_shapes[lvl][0]*lvl_shapes[lvl][1]] , device=inputs[lvl].device)  # 两个起点
                valid_ratios = torch.ones(bs,2,2 , device=inputs[lvl].device)  # 2尺度全部有效  这个体现bs  注意是2bs,随着q
                single_shapes = torch.tensor(lvl_shapes[lvl] , device=inputs[lvl].device)[None,:] # shape转tensor  spatial_shapes不体现bs 形状是2,2: 2代表2个尺度 2代表hw
                reference_points = get_encoder_reference_points(single_shapes, valid_ratios, device=inputs[lvl].device)   # bs, h*w , 1 ,2
                
                for layer in range(self.num_fusion[lvl]):  # 自注意与交叉混合
                    inputs[lvl] = self.fusion_layers[lvl][layer](
                        query=inputs[lvl],  # bs, h*w , c
                        value=torch.cat([inputs[lvl],inputs[lvl]],dim=1),  # bs, h*w + h*w , c
                        query_pos=lvl_pos_embeds[lvl] , 
                        spatial_shapes=spatial_shapes,
                        level_start_index=level_start_index,
                        reference_points=reference_points,
                        modality_keep = keep , 
                    ) 
                inputs[lvl] = inputs[lvl].permute(0,2,1).reshape(bs,self.in_channels[lvl],lvl_shapes[lvl][0],lvl_shapes[lvl][1]).contiguous()
                inputs[lvl] = torch.cat([inputs[lvl],inputs[lvl]],dim=1) # bs,2d,h,w
        # 最后进行调整
        outs = [self.convs[i](inputs[i]) for i in range(len(inputs))]
        # outs 每一个尺度的特征是 bs, 256 , lvl_h , lvl_w 
        
        # 如果neck负责base in的最后一个尺度特征输出   则在这里获得
        if self.extra_convs:
            for i in range(len(self.extra_convs)):
                outs.append(self.extra_convs[i](outs[-1]))  
        # 获得额外的尺度特征 完毕
        return tuple(outs)


# 这是一个在deformable detr Encoder类的静态方法，我将其copy到这里作为一个工具方法使用
def get_encoder_reference_points(
        spatial_shapes: Tensor, valid_ratios: Tensor,
        device: Union[torch.device, str]) -> Tensor:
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
        ref = torch.stack((ref_x, ref_y), -1)
        reference_points_list.append(ref)
    reference_points = torch.cat(reference_points_list, 1)
    # [bs, sum(hw), num_level, 2]
    reference_points = reference_points[:, :, None] * valid_ratios[:, None]
    return reference_points



'''
方案1
    Vis和tir共享采样点。
    具体思想为，将vis和tir相加，然后根据叠加特征得到（一份）offset和scores。
    其中num_query = h*w+h*w 
    Offset: bs, num_query // 2 , self.num_heads, self.num_levels, self.num_points, 2
    Scores : bs, num_query // 2 , self.num_heads, self.num_levels, self.num_points 
    然后我们在dim=1复制这一份offset和scores让vis和tir使用。这两个模态采到的特征点是相同位置的。复制后：
    Offset: bs, num_query , self.num_heads, self.num_levels, self.num_points, 2
    Scores : bs, num_query , self.num_heads, self.num_levels, self.num_points
'''
import math
import warnings
from typing import Optional, no_type_check

import mmengine
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule, constant_init, xavier_init
from mmengine.registry import MODELS
from mmengine.utils import deprecated_api_warning
from torch.autograd.function import Function, once_differentiable

from mmcv.utils import IS_CUDA_AVAILABLE, IS_MLU_AVAILABLE, IS_NPU_AVAILABLE
class MultiModalDeformableAttention(BaseModule):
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
                 num_levels: int = 4,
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
            2 * embed_dims,
            num_heads * 4 * num_points  *  2,  
        )
        self.attention_weights = nn.Linear(
            2 * embed_dims,
            num_heads * 4 * num_points , 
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
                         2).repeat(1, 4 , self.num_points, 1) # 其中4表示输出尺度 前两个给q_v使用;后两个给q_t使用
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
            value = query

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
        
        # 开始共享操作
        if modality_keep : # 双模态下 
            x1 , x2 = torch.chunk(query,2,dim=1) # bs,num_query//2,dim 
            feat = torch.cat([x1,x2],dim=2) # bs,num_query//2,dim*2
            # A模态的采样点
            sampling_offsets = self.sampling_offsets(feat).view(
                bs, num_query // 2 , self.num_heads, 4 , self.num_points, 2)
            attention_weights = self.attention_weights(feat).view(
                bs, num_query // 2 , self.num_heads , 4,  self.num_points) # used for A
 
            # 处理采样点 
            # each offset : bs, num_query//2, heads, 2 , points, 2 
            A_sampling_offsets , B_sampling_offsets = torch.chunk(sampling_offsets,2,dim=3)
            # each weight : bs, num_query//2, heads , 2 , points 
            A_attention_weights , B_attention_weights = torch.chunk(attention_weights,2,dim=3)
            # softmax
            A_attention_weights = A_attention_weights.view(bs, num_query // 2 , self.num_heads, -1) 
            A_attention_weights = A_attention_weights.softmax(-1) 
            A_attention_weights = A_attention_weights.view(bs, num_query // 2 , self.num_heads , 2 , self.num_points )
            B_attention_weights = B_attention_weights.view(bs, num_query //2 , self.num_heads , -1) 
            B_attention_weights = B_attention_weights.softmax(-1) 
            B_attention_weights = B_attention_weights.view(bs, num_query // 2 , self.num_heads , 2 , self.num_points)
              
            # 合并 bs, num_query, heads, 2 , points , [2] (if offset)
            sampling_offsets = torch.cat([A_sampling_offsets,B_sampling_offsets],dim=1) 
            attention_weights = torch.cat([A_attention_weights,B_attention_weights],dim=1) 
        else : # 单模态下  直接操作
            double_query = torch.cat([query,query],dim=-1)
            sampling_offsets = self.sampling_offsets(double_query).view(
                bs, num_query , self.num_heads, 4 , self.num_points, 2)
            attention_weights = self.attention_weights(double_query).view(
                bs, num_query , self.num_heads , 4,  self.num_points) 
 
            # 处理采样点 
            # each offset : bs, num_query , heads, 2 , points, 2 
            A_sampling_offsets , B_sampling_offsets = torch.chunk(sampling_offsets,2,dim=3)
            # each weight : bs, num_query , heads , 2 , points 
            A_attention_weights , B_attention_weights = torch.chunk(attention_weights,2,dim=3)
            # 合并采样点和权重
            # each : 
            # offset : bs, num_query , heads , 2 , 2 * points , 2 
            # weights : bs, num_query , heads , 2 , 2 * points
            sampling_offsets = torch.cat([A_sampling_offsets,B_sampling_offsets],dim=4)
            attention_weights = torch.cat([A_attention_weights,B_attention_weights],dim=4) 
            # 最后对weights进行softmax
            attention_weights = attention_weights.view(bs, num_query , self.num_heads , -1) 
            attention_weights = attention_weights.softmax(-1)
            attention_weights = attention_weights.view(bs, num_query , self.num_heads , 2 , 2 * self.num_points)
        
        # 结束操作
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


class DeformableAttnBlock(BaseModule):
    def __init__(self,
                with_two_ffns = False,
                attn_cfg: OptConfigType = dict(
                    embed_dims=256, 
                    num_heads=8, 
                    num_points = 4,
                    dropout=0.0),
                ffn_cfg: OptConfigType = dict(
                    embed_dims=256,
                    feedforward_channels=1024,
                    num_fcs=2,
                    add_identity=True,
                    ffn_drop=0.,
                    act_cfg=dict(type='ReLU', inplace=True)),
                init_cfg: OptConfigType = None) -> None:

        super().__init__(init_cfg=init_cfg)

        self.attn_cfg = attn_cfg
        if 'batch_first' not in self.attn_cfg:
            self.attn_cfg['batch_first'] = True
        else:
            assert self.attn_cfg['batch_first'] is True, 'First \
            dimension of all DETRs in mmdet is `batch`, \
            please set `batch_first` flag.'
        self.with_two_ffns = with_two_ffns
        self.ffn_cfg = ffn_cfg
        self._init_layers()

    def _init_layers(self) -> None:
        """Initialize self_attn, ffn, and norms."""
        # self.attn = MultiScaleDeformableAttention(**self.attn_cfg)
        self.attn = MultiModalDeformableAttention(**self.attn_cfg)
        self.embed_dims = self.attn.embed_dims
        
        norms_list = [
            # RMSNorm(dim=self.embed_dims)
            build_norm_layer(dict(type='LN'), self.embed_dims)[1]
            for _ in range(2)
        ]
        self.norms = ModuleList(norms_list)
        # self.ffn =  FFN(**self.ffn_cfg)
        self.ffn = FeedForward(**self.ffn_cfg)
        
    def forward(self,
            query: Tensor,
            value: Tensor = None,
            query_pos: Tensor = None,
            key_pos: Tensor = None,
            attn_mask: Tensor = None,
            key_padding_mask: Tensor = None,
            modality_keep : bool = True ,
            **kwargs) -> Tensor:
        
        if self.with_two_ffns :  # 交叉分支
            # attn是共享的
            normed_q = self.norms[0](query)  # 对q归一化
            query = self.attn(
                query=normed_q,
                value=value,
                identity = query , 
                query_pos=query_pos,
                key_pos=key_pos,
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask,
                **kwargs)
            
            keep = kwargs.get('keep')
            if keep : # 双模态 到此query应该从bs维度上劈开  此时query形状是2*bs,h*w,dim
                bs = query.size(0) 
                A , B = torch.split(query , bs // 2, dim=0) # 每一个形状是bs,h*w,dim 
                normed_A, normed_B = torch.split(self.norms[1](query) , bs // 2,dim=0)
                sub_A = self.ffn1(normed_A) # 没有残差 bs, h * w , dim / 2
                sub_B = self.ffn2(normed_B) # 没有残差 bs, h * w , dim / 2 
                # 将sub在dim维度上拼在一起 
                fusion = torch.cat([sub_A,sub_B] , dim = -1) # bs, h * w , dim 
                fusion = self.ffn(fusion)   # bs, h * w , dim 
                # 然后把两个模态拼回去
                query = torch.cat([A + fusion ,B + fusion] , dim=0)  # 2*bs,h*w,dim 
            else :  # 单模态
                normed_x = self.norms[1](query)
                sub_A = self.ffn1(normed_x) # bs,h * w , dim/2
                sub_B = self.ffn2(normed_x) # bs,h * w , dim/2 
                AB = torch.cat([sub_A,sub_B],dim=-1) # bs,h*w,dim 
                AB = self.ffn(AB)   # bs, h * w , dim 
                query = query + AB  # bs, h * w , dim 
        else :   #  自注意分支
            query = self.attn(
                query=query, 
                value=value,
                identity = query , 
                query_pos=query_pos,
                key_pos=key_pos,
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask,
                modality_keep = modality_keep , 
                **kwargs)
            query = self.norms[0](query)
            # query = self.ffn(self.norms[1](query) , identity=query)
            query = self.ffn(query) +  query 
            query = self.norms[1](query)
        return query




class RMSNorm(nn.Module):
    """
    Initialize the RMSNorm normalization layer.

    Args:
        dim (int): The dimension of the input tensor.
        eps (float, optional): A small value added to the denominator for numerical stability. Default is 1e-6.

    Attributes:
        eps (float): A small value added to the denominator for numerical stability.
        weight (nn.Parameter): Learnable scaling parameter.

    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor):
        x = log_stats(x, "resid")
        output = self._norm(x.float())
        return (output * self.weight.float()).type_as(x)

    def reset_parameters(self):
        torch.nn.init.ones_(self.weight)  # type: ignore


# FFN
class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        bias = False , 
    ):
        super().__init__()


        self.dim = dim
        self.hidden_dim = hidden_dim

        self.w1 = nn.Linear(
            dim,
            hidden_dim,
            bias=bias,
        )
        self.w3 = nn.Linear(
            dim,
            hidden_dim,
            bias=bias,
        )
        self.w2 = nn.Linear(
            hidden_dim,
            dim,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # B S D
        x1 = self.w1(x.view_as(x))
        x3 = self.w3(x.view_as(x))
        output = self.w2(F.silu(x1) * x3)
        return output

    def reset_parameters(self, init_std=None, factor=1.0):
        in_init_std = init_std or (self.dim ** (-0.5))
        out_init_std = init_std or (self.hidden_dim ** (-0.5))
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

