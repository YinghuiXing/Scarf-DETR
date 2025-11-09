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
from mmengine.model import ModuleList
from mmdet.models.layers import  DetrTransformerEncoderLayer
from mmdet.models.layers import SinePositionalEncoding
from mmcv.ops import MultiScaleDeformableAttention
from mmengine.logging import MMLogger
from mmengine.runner.checkpoint import CheckpointLoader , load_state_dict
from collections import OrderedDict

'''
修改日志:
2024.11.27下午 2号机器完善此文件  实现主体是可变形交叉注意力
2024.11.27晚上 1号机器同步了2号机器修改  察觉query_pos可能有点问题 做出修改  但可能没多大影响 因为query_pos在计算的时候只是bs没对上 加法的时候应该自动广播了
2024.11.28上午 2号机器同步了1号机器修改  将DA的初始化使之与lvl特征有关  低级的特征采样多  高级的特征采样少 并且dropout=0.1 FFN的内维度和输入维度有关

2024.11.30 新建文件 

'''

import torch
import torch.nn as nn
import torch.nn.functional as F




# 初始化EncoderLayer需要两个字典  self_attn_cfg 以及 一个ffn_cfg
class DeformableCrossAttnLayer(BaseModule):

    def __init__(self,
                 cross_attn_cfg: OptConfigType = dict(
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
                 norm_cfg: OptConfigType = dict(type='LN'),
                 init_cfg: OptConfigType = None) -> None:

        super().__init__(init_cfg=init_cfg)

        self.cross_attn_cfg = cross_attn_cfg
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
        """Initialize self_attn, ffn, and norms."""
        self.cross_attn = MultiScaleDeformableAttention(**self.cross_attn_cfg)
        self.embed_dims = self.cross_attn.embed_dims
        self.ffn = FFN(**self.ffn_cfg)
        norms_list = [
            build_norm_layer(self.norm_cfg, self.embed_dims)[1]
            for _ in range(2)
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

        query = self.cross_attn(
            query=query,
            key=key,
            value=value,
            query_pos=query_pos,
            key_pos=key_pos,
            attn_mask=cross_attn_mask,
            key_padding_mask=key_padding_mask,
            **kwargs)
        query = self.norms[0](query)
        query = self.ffn(query)
        query = self.norms[1](query)

        return query


class DeformableSelfAttnLayer(BaseModule):

    def __init__(self,
                 self_attn_cfg: OptConfigType = dict(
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
                 norm_cfg: OptConfigType = dict(type='LN'),
                 init_cfg: OptConfigType = None) -> None:

        super().__init__(init_cfg=init_cfg)

        self.self_attn_cfg = self_attn_cfg
        if 'batch_first' not in self.self_attn_cfg:
            self.self_attn_cfg['batch_first'] = True
        else:
            assert self.self_attn_cfg['batch_first'] is True, 'First \
            dimension of all DETRs in mmdet is `batch`, \
            please set `batch_first` flag.'

        self.ffn_cfg = ffn_cfg
        self.norm_cfg = norm_cfg
        self._init_layers()

    def _init_layers(self) -> None:
        """Initialize self_attn, ffn, and norms."""
        self.self_attn = MultiScaleDeformableAttention(**self.self_attn_cfg)
        self.embed_dims = self.self_attn.embed_dims
        self.ffn = FFN(**self.ffn_cfg)
        norms_list = [
            build_norm_layer(self.norm_cfg, self.embed_dims)[1]
            for _ in range(2)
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
            key=key,
            value=value,
            query_pos=query_pos,
            key_pos=key_pos,
            attn_mask=self_attn_mask,
            key_padding_mask=key_padding_mask,
            **kwargs)
        query = self.norms[0](query)
        query = self.ffn(query)
        query = self.norms[1](query)

        return query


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

@MODELS.register_module()
class RGBT_ModalityAgnosticFusion3(BaseModule):
    def __init__(
        self,
        in_channels: List[int],
        out_channels: int,
        kernel_size: int = 3,
        num_heads : List[int] = [3,6,12,24] , 
        lvl_layers : int = 2 ,   # 每一层lvl进行三层
        learnable_mask : int = 32 , 
        conv_cfg: OptConfigType = None,
        # norm_cfg: OptConfigType = None,
        # norm_cfg: OptConfigType = dict(type='LN'),
        norm_cfg :OptConfigType = dict(type='GN', num_groups=32),
        act_cfg: OptConfigType = dict(type='ReLU'),
        bias: Union[bool, str] = 'auto',
        num_outs: int = None,
        init_cfg: OptMultiConfig = dict(
            type='Xavier', layer='Conv2d', distribution='uniform'),
        )-> None:
        
        super().__init__(init_cfg=init_cfg)
        assert isinstance(in_channels, list)
        
        self.extra_convs = None
        if num_outs is None:
            num_outs = len(in_channels)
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
                        in_channel * 2 ,
                        3,
                        stride=2,
                        padding=1,
                        conv_cfg=conv_cfg,
                        norm_cfg=norm_cfg,
                        act_cfg=act_cfg,
                        bias=bias))
            # 改造in channels
            in_channels.append(in_channels[-1]*2)
        self.in_channels = in_channels
        self.lvl_layers = lvl_layers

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
        
        self.learnable_mask = nn.Parameter(torch.randn(learnable_mask,learnable_mask))
        self.cross_layers = nn.ModuleList() # q与kv不同模态
        self.self_layers = nn.ModuleList()  # q与kv相同模态
        for lvl , in_channel in enumerate(in_channels):
            cross_layers = nn.ModuleList()
            self_layers = nn.ModuleList() 
            for layer in range(self.lvl_layers) :
                cross_layer_cfg=dict(
                    cross_attn_cfg=dict(embed_dims=in_channel, 
                                        num_levels=1,
                                        num_heads = num_heads[layer],
                                        num_points = 4 , 
                                        dropout=0.0),  
                    ffn_cfg=dict(embed_dims=in_channel, 
                                feedforward_channels=int(in_channel * 2) , 
                                ffn_drop=0.0)) 
                self_layer_cfg=dict(
                    self_attn_cfg=dict(embed_dims=in_channel, 
                                        num_levels=1,
                                        num_heads = num_heads[layer],
                                        num_points = 4 , 
                                        dropout=0.0),  
                    ffn_cfg=dict(embed_dims=in_channel, 
                                feedforward_channels=int(in_channel * 2) , 
                                ffn_drop=0.0)) 
                cross_layers.append(DeformableCrossAttnLayer(**cross_layer_cfg))
                self_layers.append(DeformableSelfAttnLayer(**self_layer_cfg))
            self.cross_layers.append(cross_layers)
            self.self_layers.append(self_layers)

        # 定义完毕     长度为4 每个元素的长度是lvl fusion layers
          
    
        self.convs = nn.ModuleList()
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

            # print("before" , self.convs[0].conv.weight.data)
            # print("before" , self.extra_convs[0].conv.weight.data)
            # load state_dict
            load_state_dict(self,state_dict,False,logger='current')
            # print("after" , self.convs[0].conv.weight.data)
            # print("after" , self.extra_convs[0].conv.weight.data)
            # exit()
            

    def forward(self, inputs: List[Tuple[Tensor]]) -> Tuple[Tensor]:   
        """Forward function."""
        # assert len(inputs[0]) == len(self.convs)  # 这个断言无论对健全模态还是缺失模态都适用
        
        
        keep = False
        bs = inputs[0][0].shape[0]  # 这个bs也是backbone看到的bs

        if len(inputs) == 2 :  # 说明传递过来的是[[rgb的四个阶段特征], [t的四个阶段特征]] 
            keep = True 
            tmp = []
            for rgb_feature, t_feature in zip(inputs[0], inputs[1]):
                # 按照bs通道concat
                tmp.append(torch.cat([rgb_feature , t_feature] , dim = 0))  # size : 2 * bs , c , h , w  前bs和后bs是相同一对
            inputs = tmp 
        else : 
            inputs = inputs[0]
        
        
        # 额外的尺度特征
        if self.extra_convs:
            for i in range(len(self.extra_convs)):
                inputs.append(self.extra_convs[i](inputs[-1]))  
        # 额外的尺度特征 完毕
        
        
        if keep :  
            lvl_pos_embeds = []
            for lvl , feat in enumerate(inputs) :
                c = feat.size(1)
                pos_embed = self.positional_encoding[lvl](mask=None, input=feat).view(2 * bs , c, -1).permute(0, 2, 1)  # 2 * bs , lvl_h* lvl_w , lvl_c
                pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)   # 2 * bs , lvl_h* lvl_w , lvl_c  自动广播
                lvl_pos_embeds.append(pos_embed)   # 2 * bs , lvl_h* lvl_w , lvl_c
            
            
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
                for layer in range(self.lvl_layers):  # 自注意与交叉混合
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
                x , y = torch.split(inputs[lvl] , bs , dim=0)
                kv = torch.cat([y,x],dim=0)  # 在2bs上 是[tir,vis]
                
                cross_q = cross_q.view(-1, c , feat_shape[0] * feat_shape[1]).permute(0, 2, 1).contiguous()  # 2 * bs, h*w , c
                kv = kv.view(-1, c , feat_shape[0] * feat_shape[1]).permute(0, 2, 1).contiguous() # 2 * bs, h*w , c
                
                for layer in range(self.lvl_layers):  # 自注意与交叉混合
                    cross_q = self.cross_layers[lvl][layer](
                        query=cross_q,  # 2 * bs, h*w , c
                        value=kv,  # 2 * bs, h*w , c
                        query_pos=lvl_pos_embeds[lvl],  # 2 * bs , lvl_h* lvl_w , lvl_c
                        spatial_shapes=spatial_shapes,
                        level_start_index=level_start_index,
                        reference_points=reference_points,
                    ) 
   
                self_q = self_q.view(-1, feat_shape[0] , feat_shape[1] , c).permute(0, 3 ,1, 2).contiguous()  #  2 * bs , c , h , w 
                q1 , q2 = torch.split(self_q , bs , dim = 0)
                self_q = torch.cat((q1,q2) , dim=1) # bs , 2c , h , w 
                
                cross_q = cross_q.view(-1, feat_shape[0] , feat_shape[1] , c).permute(0, 3 ,1, 2).contiguous()  #  2 * bs , c , h , w 
                q1 , q2 = torch.split(cross_q , bs , dim = 0)
                cross_q = torch.cat((q1,q2) , dim=1) # bs , 2c , h , w 
                # # 这里需要让mask参与计算
                mask = self.learnable_mask
                mask = mask * 0.0 + torch.ones_like(mask) 
                mask = F.interpolate(
                    mask.unsqueeze(0).unsqueeze(0),  # Add batch dims
                    size=feat_shape,  # Target size
                    mode='bilinear',  # Use bilinear interpolation
                    align_corners=False
                )  # 1,1,h,w
                # 再在bs和c上虚拟扩充
                mask = mask.expand(bs, 2 * c , -1, -1) 
                inputs[lvl] = self_q + cross_q * mask # bs , 2c , h , w 
        else : 
            lvl_pos_embeds = []
            for lvl , feat in enumerate(inputs) :
                c = feat.size(1)
                pos_embed = self.positional_encoding[lvl](mask=None, input=feat).view( bs , c, -1).permute(0, 2, 1)  # 2 * bs , lvl_h* lvl_w , lvl_c
                pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)   # bs , lvl_h* lvl_w , lvl_c  自动广播
                lvl_pos_embeds.append(pos_embed)   # bs , lvl_h* lvl_w , lvl_c
            
            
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
                for layer in range(self.lvl_layers):  # 自注意与交叉混合
                    self_q = self.self_layers[lvl][layer](
                        query=self_q,  # bs, h*w , c
                        value=self_q,  # bs, h*w , c
                        query_pos=lvl_pos_embeds[lvl],  # bs , lvl_h* lvl_w , lvl_c
                        spatial_shapes=spatial_shapes,
                        level_start_index=level_start_index,
                        reference_points=reference_points,
                    ) 
 
                # 计算cross
                cross_q = inputs[lvl].clone()   #
                cross_q = cross_q.view(-1, c , feat_shape[0] * feat_shape[1]).permute(0, 2, 1).contiguous()  # bs, h*w , c
                
                for layer in range(self.lvl_layers):  
                    cross_q = self.cross_layers[lvl][layer](
                        query=cross_q,  # bs, h*w , c
                        value=cross_q,  # bs, h*w , c
                        query_pos=lvl_pos_embeds[lvl],  # bs , lvl_h* lvl_w , lvl_c
                        spatial_shapes=spatial_shapes,
                        level_start_index=level_start_index,
                        reference_points=reference_points,
                    ) 
  
                self_q = self_q.view(-1, feat_shape[0] , feat_shape[1] , c).permute(0, 3 ,1, 2).contiguous()  #  bs , c , h , w 

                cross_q = cross_q.view(-1, feat_shape[0] , feat_shape[1] , c).permute(0, 3 ,1, 2).contiguous()  #   bs , c , h , w 
                      
                # 这里需要让mask参与计算
                mask = self.learnable_mask
                mask = F.interpolate(
                    mask.unsqueeze(0).unsqueeze(0),  # Add batch and channel dims
                    size=feat_shape,  # Target size
                    mode='bilinear',  # Use bilinear interpolation
                    align_corners=False
                )
                mask = mask.expand( bs ,  c , -1, -1) 
                tot = self_q + cross_q * mask  # bs , c , h , w 
                inputs[lvl] = torch.cat([tot,tot],dim=1) # bs, 2c , h , w
            
        # 最后进行调整
        outs = [self.convs[i](inputs[i]) for i in range(len(inputs))]
        return tuple(outs)         