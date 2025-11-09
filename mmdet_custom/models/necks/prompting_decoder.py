# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Tuple, Union

import torch.nn as nn
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from torch import Tensor
from mmdet.registry import MODELS
from mmdet.utils import OptConfigType, OptMultiConfig
from timm.models.layers import DropPath
from mmengine.model import ModuleList
import torch
from timm.models.vision_transformer import Block, Mlp
import numpy as np
from random import sample
import torch.nn.functional as F
from .util import get_2d_sincos_pos_embed , get_1d_sincos_pos_embed_from_grid
from mmdet.models.layers import PatchEmbed 

# 处理的x的形状为  [[tensor0,...,3],[tensor0,...,3]]
# 发送给普通Decoder形式是[rgb_tensorx,t_tensorx]
@MODELS.register_module()
class RGBT_HierarchicalPromptingDecoder(BaseModule) :
    """
    RGBT_PromtingDecoder is designed for fusing rgb and thermal modalities into a uniform repersentation.

    Args:
    """

    def __init__(
        self,
        decoder_embed_dim:int , 
        out_channels : int , 
        in_channels: List[int],
        scenery_token : List[int] , 
        decoder_depths : List[int] ,
        init_cfg: OptMultiConfig = dict(
            type='Xavier', layer='Conv2d', distribution='uniform')
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        self.decoders = ModuleList()
        
        for c , s , d in zip(in_channels,scenery_token,decoder_depths):
            self.decoders.append(RGBT_PromptingDecoder(in_channel=c ,out_channels = out_channels , decoder_embed_dim = decoder_embed_dim, decoder_depth= d ,
                                               decoder_num_heads=16 , num_scenery_token=s , mlp_ratio=4. , norm_layer=nn.LayerNorm))


    # 处理的x的形状为  [[tensor0,...,3],[tensor0,...,3]]
    # 发送给普通Decoder形式是[rgb_tensorx,t_tensorx]
    def forward(self, inputs: List[List[Tensor]]) -> Tuple[Tensor]:
        """Forward function."""
        rgbs , ts = inputs[0] , inputs[1] 
        # the shape of rgbs is [tensor0,tensor1,tensor2,tensor3]
        # same as t 
        outs = []
        for i  in range(len(self.decoders)):
            outs.append(self.decoders[i]([rgbs[i],ts[i]])) # rgb[i] is [bs,c,h,w]
        
        # 先记录各自的形状
        bs = outs[0].shape[0]
        c = outs[0].shape[1]
        hs = [f.shape[2] for f in outs]
        ws = [f.shape[-1] for f in outs]
        # shapes = [f.shape for f in outs]  # f is [bs,c,h,w] 
        # 转换和拼接特征
        flattened_outs = [out.flatten(2).transpose(1, 2) for out in outs]  # [bs, c, h*w] -> [bs, h*w, c]
        concat_out = torch.cat(flattened_outs, dim=1)  # [bs, L, c]

        # 生成并应用1D位置编码
        L = concat_out.size(1)
        pos = np.arange(L)
        pos_embed = nn.Parameter(torch.from_numpy(get_1d_sincos_pos_embed_from_grid(c, pos)).float().unsqueeze(0) , requires_grad=False).cuda()  # [L, c] 
        
        # pos_embed = torch.tensor(pos_embed, dtype=torch.float32).unsqueeze(0)  # [1, L, c]

        # 应用位置编码
        concat_out += pos_embed  # 自动广播

        # 转换回原始形状
        split_sizes = [out.size(2) * out.size(3) for out in outs]  # [h*w, h*w, h*w, h*w]
        split_outs = torch.split(concat_out, split_sizes, dim=1)
        outs = [out.transpose(1, 2).view(bs, c, h, w) for out, h, w in zip(split_outs, hs, ws)]
        
        return tuple(outs)
    


# 接收到的x形式是 [rgb_tensorx,t_tensorx]
class RGBT_PromptingDecoder(BaseModule):
    """_summary_

    Args:
        BaseModule (_type_): _description_

    Returns:
        _type_: _description_
    """
    def __init__(self, in_channel=3  ,  decoder_embed_dim = 256,  out_channels = 256, decoder_depth=6 , decoder_num_heads=16 ,  num_scenery_token=10 , mlp_ratio=4. , norm_layer=nn.LayerNorm ) :
        super().__init__()

        self.decoder_embed_dim = decoder_embed_dim
        self.num_scenery_token = num_scenery_token
        self.out_channels = out_channels

        
        self.patch_embed = PatchEmbed(
            in_channels=in_channel,
            embed_dims=decoder_embed_dim,
            conv_type='Conv2d',
            kernel_size=4,
            stride=4,
            norm_cfg=dict(type='LN'),
            init_cfg=None)   
        # 进model_dim出decoder_embed_dim
        # self.decoder_embed = nn.Linear(in_channel, decoder_embed_dim, bias=True)
        
        # 初始化scenery_token
        self.scenery_token = nn.Parameter(torch.randn(1, int(num_scenery_token ** 2), decoder_embed_dim))

        # 绝对位置编码的初始化  这个是加在scenery tokens上的
        decoder_pos_embed = get_2d_sincos_pos_embed(self.decoder_embed_dim, self.num_scenery_token, cls_token=False)
        self.decoder_pos_embed = nn.Parameter(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0), requires_grad=False)
        
        # 将Block串联起来
        self.decoder_blocks = nn.ModuleList([
            RGBT_PromptingDecoderBlock(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, qk_scale=None, norm_layer=norm_layer)
            for i in range(decoder_depth)])

        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, out_channels, bias=True)
    
    # 接收到的x形式是 x = [rgb_tensorx,t_tensorx]
    def forward(self, x):
        
        rgb , t = x[0], x[1]  # 拆分x  rgb or t shape is [bs, c , h , w]
        bs = rgb.shape[0]
        # embed tokens
        x = torch.cat((rgb, t) , dim=0)  # 2*bs,c,h,w
        x , _ = self.patch_embed(x)  # shape of rgb or t is [bs, seq len (h*w), decoder_embed_dim]
        rgb , t = x[:bs,:,:] , x[bs: , : , :]  
        
        # add pos embed
        scenery_tokens = self.scenery_token.repeat(bs, 1, 1) + self.decoder_pos_embed
        # apply Transformer blocks
        for i , blk in enumerate(self.decoder_blocks):
            scenery_tokens = blk(scenery_tokens, rgb if i % 2 == 0 else t)
                
        scenery_tokens = self.decoder_norm(scenery_tokens)
        # predictor projection
        scenery_tokens = self.decoder_pred(scenery_tokens)
        scenery_tokens = scenery_tokens.reshape(-1, self.num_scenery_token, self.num_scenery_token, self.out_channels).permute(0,3,1,2)
        return scenery_tokens
        

    
class Mix_Attention(BaseModule):
    '''
        Mix Attention 
        rgbt : k , v 
    '''
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads  # 定义头数，默认是8 
        head_dim = dim // num_heads   # 单个头的维度，是总维除以头数
        self.scale = qk_scale or head_dim ** -0.5  # 如果qk_scale是None，那么取1/根号d

        self.q = nn.Linear(dim, dim, bias=qkv_bias)  # q矩阵，进dim出dim
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)  # kv矩阵，进dim出2dim
        self.attn_drop = nn.Dropout(attn_drop)  # 以attn_drop的概率随机零化attention的输出
        self.proj = nn.Linear(dim, dim)   # 进dim出dim
        self.proj_drop = nn.Dropout(proj_drop)  # 以proj_drop的概率随机零化proj的输出

    def forward(self, x, encoding_tokens ):
        """_summary_

        Args:
            x (_type_): _description_
            rgb_encoding_tokens (_type_): _description_
            t_encoding_tokens (_type_): _description_
            ids_restore (_type_): _description_
            ids_shuffle (_type_): _description_
            ids_keep (_type_): _description_
            ids_dump (_type_): _description_

        Returns:
            _type_: _description_
        """
        """
            rgb—encoding—tokens 是某一层的rgb的特征
            t-encoding-tokens同理
            x 是 scenery tokens
            Mix attention可以完成对rgb t的融合操作
        """
        # x is scenery token , shape: [bs,L,dim]
        # full sequence shape
        B, N, C = encoding_tokens.shape  # batchsize , rgb_t token number , model dim 


        # process senery tokens, after reshape: bs , seq len, head , hidden dim , after permute: bs , head , seq len , hidden dim 
        q = self.q(x).reshape(B, x.shape[1], self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)  
        
        # process rgb,t,senery full seq , before reshape: bs, full  seq len, 2 * model dim , after reshape : bs, full seq len , 2 , head, hidden dim , after permute: 2 , bs, head, seq len , hidden dim
        kv = self.kv(encoding_tokens).reshape(B, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        
        # 切分了kv
        k, v = kv[0], kv[1]

        # attention
        # 形状是 bs, head , seq len, seq len .  其中attn的[i,j,n,m]表示是第i个样本的第j个头部的第n个位置与第m个位置的注意力分数
        attn = (q @ k.transpose(-2, -1)) * self.scale
        
        # 以最后一个维度，在seq len的范围下计算softmax
        attn = attn.softmax(dim=-1)
        
        # 对注意力矩阵分数随机置零
        attn = self.attn_drop(attn)
        
        # before transpose: bs, head, q seq, hidden dim. 
        # after transpose: bs, q seq , head , hidden dim. 
        # after reshape: bs, senery token seq len, model dim 
        x = (attn @ v).transpose(1, 2).reshape(B, x.shape[1], C)

        # output projection
        x = self.proj(x)
        x = self.proj_drop(x)
        
        return x

class RGBT_PromptingDecoderBlock(BaseModule):
    """_summary_

    Args:
        nn (_type_): _description_
    """
    """
        这里是一个decoder block的定义
        仿照milan的设计: 
        q -> ln -> q'
        q' -> Wq -> Q
        [rgb,t,q'] -> W_k,v  -> K , V
        
        Block是对mix attention的进一步封装,和mlp组合在一起,是decoder的最小单位
    """
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Mix_Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, encoding_tokens):
        x = x + self.drop_path(self.attn(self.norm1(x), encoding_tokens))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x
    