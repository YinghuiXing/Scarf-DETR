'''
此文件和重建C4有关   
此backbone继承swin
forward最后输出了patch embedding和C4
keep:
    patch embedding: 2 * bs , c (96) , patch_h , patch_w 
    c4 : 2 * bs , 768 , c4_h , c4_w
missing:
    patch embedding:  bs , c (96) , patch_h , patch_w 
    c4 :  bs , 768 , c4_h , c4_w
交给DINO的重建头 将c4重建回patch embedding的维度大小,计算MSE loss借此自监督backbone的特征
'''
# Copyright (c) OpenMMLab. All rights reserved.
import warnings
from collections import OrderedDict
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks.transformer import FFN, build_dropout
from mmengine.logging import MMLogger
from mmengine.model import BaseModule, ModuleList
from mmengine.model.weight_init import (constant_init, trunc_normal_,
                                        trunc_normal_init)
from mmengine.runner.checkpoint import CheckpointLoader
from mmengine.utils import to_2tuple

from mmdet.registry import MODELS
from mmdet.models.layers import PatchEmbed, PatchMerging
from .rgbt_swin import RGBT_SwinTransformer

@MODELS.register_module()
class Makima_SwinTransformer(RGBT_SwinTransformer):

    def __init__(self, *args , **kwargs):
        super().__init__(*args, **kwargs)


   
    def forward(self, x):
        # 检查模型输入的图片信息
        # print(x.shape)
        # visualize_tensor_images(x , "/data/yangshuo/work/exp/debug/")
        # exit()
        #####################
        bs = x.shape[0]
        full_modality = False 
        if x.shape[1] == 6 : # 否则就是[bs,3,h,w] 则不需要任何处理
            full_modality = True 
            rgb_x = x[:, :3, :, :]  # bs,c,h,w
            t_x = x[:, 3:, :, :]
            x = torch.cat((rgb_x, t_x) , dim=0)  # 2*bs,3,h,w
        # print(full_modality)
        x, hw_shape = self.patch_embed(x)
        
        ### 
        rec_target = x.clone().detach()
        rec_target = rec_target.view(-1, *hw_shape , x.shape[-1]).permute(0, 3, 1, 2 ).contiguous()
        # print("rec_target" , rec_target.shape)
        # print("hw_shape" , hw_shape)
        
        ###################################
        # 一般不使用绝对位置编码，这里基本上可以忽略
        if self.use_abs_pos_embed:
            x = x + self.absolute_pos_embed
        x = self.drop_after_pos(x)
        ###################################

        outs = []
        for i, stage in enumerate(self.stages):
            x, hw_shape, out, out_hw_shape = stage(x, hw_shape)
            if i in self.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                out = norm_layer(out)
                out = out.view(-1, *out_hw_shape,
                               self.num_features[i]).permute(0, 3, 1,
                                                             2).contiguous()
                outs.append(out)
        
        if full_modality :
            # outs is [2*bs,c,h,w]
            rgb_outs , t_outs = [] , []
            for stage in outs :  # 分裂了每一个stage的模态特征，分别装进一个列表中
                rgb_outs.append(stage[  : bs , : , : ,:])
                t_outs.append(stage[ bs :  , : , : ,:])
            ret = [rgb_outs,t_outs]  # 前stages个是rgb的不同阶段的特征输出；后面stages个是t的不同阶段的特征输出 [[rgb的四个阶段输出],[t的四个阶段的输出]]
        else :  # missing modality 
            ret = [outs]  # [[四个阶段的输出 形状是 bs,c,h,w 一共四个组成了列表  ]]
            
            
        # 这里将rec_target组成一个dict  后期直接传给重建头就行了
        last_stage = [feat[-1].clone() for feat in ret]
        last_stage = torch.cat(last_stage , dim=0) if len(last_stage) == 2 else last_stage[0] 
        # print("last_stage" , last_stage.shape)
        rec_input = dict(
            rec_target = rec_target , 
            last_stage = last_stage , 
        )
        # print(rec_input)
        # for k , v in rec_input.items():
        #     print(k , v.shape)
        # exit()
        return  ret  , rec_input