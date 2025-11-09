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
from mmdet.models.layers.transformer import DeformableDetrTransformerEncoderLayer


class DeformableAttnBlock(BaseModule):
    def __init__(self,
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
        self.ffn_cfg = ffn_cfg
        self._init_layers()

    def _init_layers(self) -> None:
        """Initialize self_attn, ffn, and norms."""
        self.attn = MultiScaleDeformableAttention(**self.attn_cfg)
        self.embed_dims = self.attn.embed_dims
        
        norms_list = [
            # RMSNorm(dim=self.embed_dims)
            build_norm_layer(dict(type='LN'), self.embed_dims)[1]
            for _ in range(2)
        ]
        self.norms = ModuleList(norms_list)
        self.ffn =  FFN(**self.ffn_cfg)
        # self.ffn = FeedForward(**self.ffn_cfg)
        
    def forward(self,
            query: Tensor,
            value: Tensor = None,
            query_pos: Tensor = None,
            key_pos: Tensor = None,
            attn_mask: Tensor = None,
            key_padding_mask: Tensor = None,
            modality_keep : bool = True ,
            **kwargs) -> Tensor:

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
        query = self.ffn(query , identity=query)
        # query = self.ffn(query) +  query 
        query = self.norms[1](query)
        return query


@MODELS.register_module()
class MAF(BaseModule):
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
        temperatures = [20] * len(in_channels)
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
                    attn_cfg=dict(
                        embed_dims=in_channel, 
                        num_levels=1,
                        num_points = 4 , 
                        dropout=0.0,
                    ),  
                    ffn_cfg=dict(
                        embed_dims=in_channel, 
                        feedforward_channels=int(in_channel * 4) , 
                        ffn_drop=0.0,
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
        
        if len(inputs) == 1 :
            inputs = [inputs[0],inputs[0]]
        
        bs = inputs[0][0].shape[0]  # 此处的bs会随着伪丢弃策略的影响而变化
        lvl_shapes = []
        lvl_pos_embeds = []
        if len(inputs) == 2 :  # 说明传递过来的是[[rgb的四个阶段特征], [t的四个阶段特征]] 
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
                tmp.append(torch.cat([rgb_feature,t_feature],dim=0)) # 2bs,h*w,c 
            inputs = tmp 
        else : 
            raise RuntimeError 

         
        for lvl in range(len(inputs)) :
            spatial_shapes = torch.tensor([lvl_shapes[lvl]] , device=inputs[lvl].device)  # 只有一个尺度 
            
            level_start_index = torch.tensor([0] , device=inputs[lvl].device)  # 只有一个尺度所以一个起点
            
            valid_ratios = torch.ones(bs,1,2 , device=inputs[lvl].device)  # 2尺度全部有效 
            
            reference_points = get_encoder_reference_points(spatial_shapes, valid_ratios, device=inputs[lvl].device)   # 2bs,h*w,2,2
            
            
            for layer in range(self.num_fusion[lvl]):  
                # 现场拼接
                x , y = torch.chunk(inputs[lvl],2,dim=0) 
                value = torch.cat([y,x],dim=0)  
                inputs[lvl] = self.fusion_layers[lvl][layer](
                    query=inputs[lvl],  # 2bs, h*w , c
                    value=value,  # 2bs, h*w , c
                    query_pos= lvl_pos_embeds[lvl],
                    spatial_shapes=spatial_shapes, # 1(lvl),2(h,w)
                    level_start_index=level_start_index, # [0]
                    reference_points=reference_points,  # 指的query的参考点
                    key_padding_mask = None ,
                ) 
            
            q1 , q2 = torch.chunk(inputs[lvl],2,dim=0) # bs,h*w,d
            q1 = q1.permute(0,2,1).reshape(bs,self.in_channels[lvl],lvl_shapes[lvl][0],lvl_shapes[lvl][1]).contiguous()
            q2 = q2.permute(0,2,1).reshape(bs,self.in_channels[lvl],lvl_shapes[lvl][0],lvl_shapes[lvl][1]).contiguous()
            # 将inputs形状转成2D
            inputs[lvl] = torch.cat([q1,q2],dim=1) # bs,2d,h,w

        # 最后进行调整
        outs = [self.convs[i](inputs[i]) for i in range(len(inputs))]
        # outs 每一个尺度的特征是 bs, 256 , lvl_h , lvl_w 
        
        # 如果neck负责base in的最后一个尺度特征输出   则在这里获得
        if self.extra_convs:
            for i in range(len(self.extra_convs)):
                outs.append(self.extra_convs[i](outs[-1]))  
        # 获得额外的尺度特征 完毕
        # print("outs shape : " , [x.shape for x in outs])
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

