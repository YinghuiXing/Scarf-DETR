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
from mmdet.models.layers import  (  SinePositionalEncoding   )
from mmcv.ops import MultiScaleDeformableAttention
from mmengine.logging import MMLogger
from mmengine.runner.checkpoint import CheckpointLoader , load_state_dict
from collections import OrderedDict
from mmengine.model import ModuleList
from .probe import log_stats
from torch.utils.checkpoint import checkpoint
from functools import partial
@MODELS.register_module()
class RGBT_MAFNeck(BaseModule):
    def __init__(
        self,
        in_channels: List[int],
        out_channels: int,
        num_heads : List[int] = [3,6,12,24] , 
        self_branch_layers : List[int] = [1,1,2,3] , 
        cross_branch_layers : List[int] = [1,1,2,3] , 
        out_scales : int = 4 , 
        conv_cfg: OptConfigType = None,
        bias: Union[bool, str] = 'auto',
        norm_cfg :OptConfigType = dict(type='GN', num_groups=32),
        act_cfg: OptConfigType = dict(type='ReLU'),
        init_cfg: OptMultiConfig = dict(
            type='Xavier', layer='Conv2d', distribution='uniform'),
        )-> None:
        
        super().__init__(init_cfg=init_cfg)
        assert isinstance(in_channels, list)
        
        self.in_channels = in_channels
        self.self_branch_layers = self_branch_layers
        self.cross_branch_layers = cross_branch_layers
        self.out_channels = out_channels
        # 在这里对四层lvl实现对应的FusionLayer
        self.positional_encoding = nn.ModuleList(
            SinePositionalEncoding(
                num_feats= in_channel // 2,
                temperature = int(10 ** (i+1)) ,
                normalize=True
            )  
            for i , in_channel in enumerate(in_channels)
        )
        
        # 给每一个lvl定制一个PE
        self.level_embed = nn.ParameterList(
            nn.Parameter(torch.Tensor(1, in_channel)) for in_channel in in_channels
        )
        
        
        # 两分支
        self.cross_layers = nn.ModuleList() # q与kv不同模态
        self.self_layers = nn.ModuleList()  # q与kv相同模态
        for lvl , in_channel in enumerate(in_channels):
            cross_layers = nn.ModuleList()
            self_layers = nn.ModuleList() 
            for layer in range(self.self_branch_layers[lvl]) :
                self_layer_cfg=dict(
                    with_two_ffns = False , 
                    attn_cfg=dict(
                        embed_dims=in_channel, 
                        num_levels=1,
                        num_heads = num_heads[layer],
                        num_points = 4 , 
                        dropout=0.0,
                    ),  
                    # ffn_cfg=dict(
                    #     embed_dims=in_channel, 
                    #     feedforward_channels=int(in_channel * 4) , 
                    #     ffn_drop=0.0,
                    # ),
                    ffn_cfg = dict(
                        dim=in_channel,
                        hidden_dim= 4 * in_channel ,
                        add_identity=False,
                    ),  
                ) 
                self_layers.append(DeformableAttnLayer(**self_layer_cfg))
            for layer in range(self.cross_branch_layers[lvl]) :
                cross_layer_cfg=dict(
                    with_two_ffns = True , 
                    attn_cfg=dict(
                        embed_dims=in_channel, 
                        num_levels=1,
                        num_heads = num_heads[layer],
                        num_points = 4 , 
                        dropout=0.0,
                    ),  
                    # ffn_cfg=dict(
                    #     embed_dims=in_channel, 
                    #     feedforward_channels=int(in_channel * 4) , 
                    #     ffn_drop=0.0,
                    # ),
                    ffn_cfg = dict(
                        dim=in_channel,
                        hidden_dim= 4 * in_channel ,
                        add_identity=False,
                    ),  
                ) 
                cross_layers.append(DeformableAttnLayer(**cross_layer_cfg))
                
            self.cross_layers.append(cross_layers)
            self.self_layers.append(self_layers)
        # 定义完毕  
        
        # 维度投射层
        self.convs = nn.ModuleList()
        kernel_size = 3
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
        if self.init_cfg is None:
            logger.warn(f'No pre-trained weights for '
                        f'{self.__class__.__name__}, '
                        f'training start from scratch')
        else:
            if self.init_cfg['type'] != 'Pretrained' :
                return 
            ckpt = CheckpointLoader.load_checkpoint(
                self.init_cfg.checkpoint, logger=logger, map_location='cpu')
            if 'state_dict' in ckpt:
                _state_dict = ckpt['state_dict']
            elif 'model' in ckpt:
                _state_dict = ckpt['model']
            else:
                _state_dict = ckpt

            state_dict = OrderedDict()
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
            

    def forward(self, inputs: List[Tuple[Tensor]]) -> Tuple[Tensor]:   
        """Forward function."""
 
        
        keep = False
        bs = inputs[0][0].shape[0]  # bs是用户在数据集cfg中设置的batchsize

        if len(inputs) == 2 :  # 说明传递过来的是[[rgb的四个阶段特征], [t的四个阶段特征]] 
            keep = True 
            tmp = []
            for rgb_feature, t_feature in zip(inputs[0], inputs[1]):
                # 按照bs通道concat
                tmp.append(torch.cat([rgb_feature , t_feature] , dim = 0))  # size : 2 * bs , c , h , w  前bs和后bs是相同一对
            inputs = tmp 
        else : 
            inputs = inputs[0]
        
        lvl_pos_embeds = []
        for lvl , feat in enumerate(inputs) :
            c = feat.size(1)
            bs_dim = 2*bs if keep else bs 
            pos_embed = self.positional_encoding[lvl](mask=None, input=feat).view( bs_dim , c, -1).permute(0, 2, 1) 
            pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)   # bs_dim , lvl_h* lvl_w , lvl_c  自动广播
            lvl_pos_embeds.append(pos_embed)   # bs_dim , lvl_h* lvl_w , lvl_c
        
        if keep :  
            for lvl in range(len(inputs)) :
                # 计算self
                feat_shape = inputs[lvl].shape[2:]  # lvl_h,lvl_w
                c = inputs[lvl].shape[1]  # lvl_c
                
                self_q = inputs[lvl].clone()  # rgb在前，t在后  shape:2*bs,c,h,w  对于2bs，是[vis,tir]
                self_q = self_q.view(-1, c , feat_shape[0] * feat_shape[1]).permute(0, 2, 1).contiguous()  # 2 * bs, h*w , c
                
                spatial_shapes = torch.tensor(feat_shape, device=self_q.device)[None,:]  # shape转tensor  spatial_shapes不体现bs 形状是1,2 1代表1个尺度 2代表hw
                level_start_index = torch.tensor([0] , device=self_q.device)  # 单尺度0就是起点  只有一维
                valid_ratios = torch.ones(2 * bs,1,2 , device=self_q.device)  # 单尺度全部有效  这个体现bs  注意是2bs,随着q
                reference_points = get_encoder_reference_points(spatial_shapes, valid_ratios, device=self_q.device)   # 参考点无更新
                # 
                for layer in range(self.self_branch_layers[lvl]):  # 自注意与交叉混合
                    self_q = self.self_layers[lvl][layer](
                        query=self_q,  # 2 * bs, h*w , c
                        value=self_q,  # 2 * bs, h*w , c
                        query_pos=lvl_pos_embeds[lvl],  # 2 * bs , lvl_h* lvl_w , lvl_c
                        spatial_shapes=spatial_shapes,
                        level_start_index=level_start_index,
                        reference_points=reference_points,
                    ) 
                
                # 计算cross
                cross_q = inputs[lvl].clone()   # rgb在前，t在后  shape:2*bs,c,h,w  对于2bs，是[vis,tir]
                # 先将out沿着bs切分
                x , y = torch.split(cross_q , bs , dim=0)
                kv = torch.cat([y,x],dim=0)  # 在2bs上 是[tir,vis]
                
                cross_q = cross_q.view(-1, c , feat_shape[0] * feat_shape[1]).permute(0, 2, 1).contiguous()  # 2 * bs, h*w , c
                kv = kv.view(-1, c , feat_shape[0] * feat_shape[1]).permute(0, 2, 1).contiguous() # 2 * bs, h*w , c
                
                for layer in range(self.cross_branch_layers[lvl]):  # 自注意与交叉混合
                    cross_q = self.cross_layers[lvl][layer](
                        query=cross_q,  # 2 * bs, h*w , c
                        value=kv,  # 2 * bs, h*w , c
                        query_pos=lvl_pos_embeds[lvl],  # 2 * bs , lvl_h* lvl_w , lvl_c
                        spatial_shapes=spatial_shapes,
                        level_start_index=level_start_index,
                        reference_points=reference_points,
                        keep = keep , 
                    ) 
   
                self_q = self_q.view(-1, feat_shape[0] , feat_shape[1] , c).permute(0, 3 ,1, 2).contiguous()  #  2 * bs , c , h , w 
                q1 , q2 = torch.split(self_q , bs , dim = 0)
                self_q = torch.cat((q1,q2) , dim=1) # bs , 2c , h , w 
                
                cross_q = cross_q.view(-1, feat_shape[0] , feat_shape[1] , c).permute(0, 3 ,1, 2).contiguous()  #  2 * bs , c , h , w 
                q1 , q2 = torch.split(cross_q , bs , dim = 0)
                cross_q = torch.cat((q1,q2) , dim=1) # bs , 2c , h , w 
                inputs[lvl] = self_q + cross_q  # bs , 2c , h , w 
        else : 
            
            for lvl in range(len(inputs)) :
                # 计算self
                self_q = inputs[lvl].clone()  # shape:bs,c,h,w 
                feat_shape = inputs[lvl].shape[2:]  # lvl_h,lvl_w
                c = inputs[lvl].shape[1]  # lvl_c
                self_q = self_q.view(-1, c , feat_shape[0] * feat_shape[1]).permute(0, 2, 1).contiguous()  # bs, h*w , c
                
                spatial_shapes = torch.tensor(feat_shape, device=self_q.device)[None,:]  # shape转tensor  spatial_shapes不体现bs 形状是1,2 1代表1个尺度 2代表hw
                level_start_index = torch.tensor([0] , device=self_q.device)  # 单尺度0就是起点  只有一维
                valid_ratios = torch.ones(bs,1,2 , device=self_q.device)  # 单尺度全部有效  这个体现bs  注意是2bs,随着q
                reference_points = get_encoder_reference_points(spatial_shapes, valid_ratios, device=self_q.device)   # 参考点无更新
                # 
                for layer in range(self.self_branch_layers[lvl]):  # 自注意与交叉混合
                    self_q = self.self_layers[lvl][layer](
                        query=self_q,  # bs, h*w , c
                        query_pos=lvl_pos_embeds[lvl],  # bs , lvl_h* lvl_w , lvl_c
                        spatial_shapes=spatial_shapes,
                        level_start_index=level_start_index,
                        reference_points=reference_points,
                    ) 
 
                # 计算cross
                cross_q = inputs[lvl].clone()   #
                cross_q = cross_q.view(-1, c , feat_shape[0] * feat_shape[1]).permute(0, 2, 1).contiguous()  # bs, h*w , c
                
                for layer in range(self.cross_branch_layers[lvl]):  
                    cross_q = self.cross_layers[lvl][layer](
                        query=cross_q,  # bs, h*w , c
                        value=cross_q,  # bs, h*w , c
                        query_pos=lvl_pos_embeds[lvl],  # bs , lvl_h* lvl_w , lvl_c
                        spatial_shapes=spatial_shapes,
                        level_start_index=level_start_index,
                        reference_points=reference_points,
                        keep = False ,
                    ) 
  
                self_q = self_q.view(-1, feat_shape[0] , feat_shape[1] , c).permute(0, 3 ,1, 2).contiguous()  #  bs , c , h , w 

                cross_q = cross_q.view(-1, feat_shape[0] , feat_shape[1] , c).permute(0, 3 ,1, 2).contiguous()  #   bs , c , h , w 
                      
                tot = self_q + cross_q   # bs , c , h , w 
                inputs[lvl] = torch.cat([tot,tot],dim=1) # bs, 2c , h , w
            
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




class DeformableAttnLayer(BaseModule):
    def __init__(self,
                with_two_ffns = False,
                attn_cfg: OptConfigType = dict(
                    embed_dims=256, 
                    num_heads=8, 
                    num_points = 4,
                    dropout=0.0),
                ffn_cfg: OptConfigType = dict(
                    dim=256,
                    hidden_dim= 4 * 256 ,
                    add_identity=False,
                    ),
                # ffn_cfg: OptConfigType = dict(
                #      embed_dims=256,
                #      feedforward_channels=1024,
                #      num_fcs=2,
                #      add_identity=True,
                #      ffn_drop=0.,
                #      act_cfg=dict(type='ReLU', inplace=True)),
                norm_cfg: OptConfigType = dict(type='LN'),  # 实际上没有使用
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
        self.norm_cfg = norm_cfg
        self.ffn_cfg = ffn_cfg
        self._init_layers()

    def _init_layers(self) -> None:
        """Initialize self_attn, ffn, and norms."""
        self.attn = MultiScaleDeformableAttention(**self.attn_cfg)
        self.embed_dims = self.attn.embed_dims
        self.ffn = FeedForward(**self.ffn_cfg)
        # self.ffn = FFN(**self.ffn_cfg)
        self.ffn.reset_parameters(None, factor=0.1)
        norms_list = [
            RMSNorm(dim=self.embed_dims)
            # build_norm_layer(self.norm_cfg, self.embed_dims)[1]
            for _ in range(2)
        ]
        self.norms = ModuleList(norms_list)

        
        if self.with_two_ffns :
            self.ffn2 = FeedForward(**self.ffn_cfg)
            # self.ffn2 = FFN(**self.ffn_cfg)
            self.ffn2.reset_parameters(None, factor=0.1)
        
    def forward(self,
            query: Tensor,
            value: Tensor = None,
            query_pos: Tensor = None,
            key_pos: Tensor = None,
            attn_mask: Tensor = None,
            key_padding_mask: Tensor = None,
            **kwargs) -> Tensor:
        
        if self.with_two_ffns :  # 交叉分支
            # attn是共享的
            normed_q = self.norms[0](query)  # 对q归一化
            # normed_v = self.norms[0](value)  # 对v归一化
            query = self.attn(
                query=normed_q,
                # value=normed_v,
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
                A , B = torch.split(query , bs // 2, dim=0) 
                normed_A, normed_B = torch.split(self.norms[1](query) , bs // 2,dim=0) 
                A = checkpoint(self.ffn  , normed_A) + A
                B = checkpoint(self.ffn2 , normed_B) + B
                # 然后把两个模态拼回去
                query = torch.cat([A,B] , dim=0)
            else :  # 单模态
                normed_x = self.norms[1](query)
                A = checkpoint(self.ffn  , normed_x) + query
                B = checkpoint(self.ffn2 , normed_x) + query
                query = A * 0.5 + B * 0.5 
        else :   #  自注意分支 + 汇聚层
            normed_q = self.norms[0](query)
            query = self.attn(
                query=normed_q, 
                value=value,
                identity = query , 
                query_pos=query_pos,
                key_pos=key_pos,
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask,
                **kwargs)
            query = checkpoint(self.ffn  , self.norms[1](query) ) + query
    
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



class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        add_identity=True,
    ):
        super().__init__()


        self.dim = dim
        self.hidden_dim = hidden_dim
        self.add_identity = add_identity

        self.w1 = nn.Linear(
            dim,
            hidden_dim,
            bias=False,
        )
        self.w3 = nn.Linear(
            dim,
            hidden_dim,
            bias=False,
        )
        self.w2 = nn.Linear(
            hidden_dim,
            dim,
            bias=False,
        )

    def forward(self, x: torch.Tensor , identity=None) -> torch.Tensor:
        # B S D
        if self.add_identity and identity is None: 
            identity = x
        assert not self.add_identity and identity is  None , "add_identity must be consistence with 'arg identity'"
        x1 = self.w1(x.view_as(x))
        x3 = self.w3(x.view_as(x))
        output = self.w2(F.silu(x1) * x3)
        if not self.add_identity :
            return output
        return output + identity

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
