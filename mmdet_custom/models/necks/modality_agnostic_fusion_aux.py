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
from torch.nn.init import normal_
from mmdet.models.layers import SinePositionalEncoding



class DimMapper(BaseModule):
    '''
        接收形状是bs,N,dim的tensor
    '''
    def __init__(
        self , 
        input_dim = 384 , 
        hidden_dim = 512 ,
        output_dim = 256 ,
        dropout = 0.1 , 
        init_cfg: OptMultiConfig = dict(
        type='Xavier', layer='Conv2d', distribution='uniform'),
        
        ) :
        super().__init__(init_cfg=init_cfg)
        self.ffn = nn.Sequential(
            nn.Linear(input_dim , hidden_dim) ,
            nn.ReLU() ,
            nn.Dropout(dropout) ,
            nn.Linear(hidden_dim , output_dim) , 
            nn.LayerNorm(output_dim) ,
        )
    
    def forward(self,x) :
        return self.ffn(x) 
        

@MODELS.register_module()
class RGBT_ModalityAgnosticFusionAux(BaseModule):
    def __init__(
        self,
        in_channels: List[int],
        intermediate_dim : int = 384 , 
        out_channels: int = 256,
        kernel_size: int = 3,
        conv_cfg: OptConfigType = None,
        # norm_cfg: OptConfigType = None,
        norm_cfg: OptConfigType = dict(type='LN'),
        act_cfg: OptConfigType = dict(type='ReLU'),
        bias: Union[bool, str] = 'auto',
        num_outs: int = None,
        init_cfg: OptMultiConfig = dict(
            type='Xavier', layer='Conv2d', distribution='uniform'),
        # makima style 
        num_aux_queries : int  = 100 , 
        aux_layer : int = 6 , 
        positional_encoding: OptConfigType = None,
        # makima style done 
        cross_attn_cfg : OptConfigType = dict(
            embed_dims=384,
            num_heads=8,
            dropout=0.0,
            batch_first=True),
        ffn_cfg: OptConfigType = dict(
            embed_dims=384,
            feedforward_channels=1024,
            num_fcs=2,
            ffn_drop=0.,
            act_cfg=dict(type='ReLU', inplace=True),)
    )-> None:
        
        super().__init__(init_cfg=init_cfg)
        assert isinstance(in_channels, list)
        self.extra_convs = None
        self.num_aux_queries = num_aux_queries 
        self.intermediate_dim = intermediate_dim
        self.out_channels = out_channels
        # for aux query to feat 
        self.positional_encoding = SinePositionalEncoding(**positional_encoding)
        num_feats = self.positional_encoding.num_feats
        assert num_feats * 2 == intermediate_dim, \
            'intermediate_dim should be exactly 2 times of num_feats. ' \
            f'Found {out_channels} and {num_feats}.'
            
        self.level_embed = nn.Parameter(torch.Tensor(len(in_channels), intermediate_dim))
        normal_(self.level_embed)
        # pe done 
        if num_outs is None:
            num_outs = len(in_channels)
        self.convs = nn.ModuleList()
        for i , in_channel in enumerate(in_channels):
            self.convs.append(
                ConvModule(
                    in_channel,
                    intermediate_dim,   # 全部调制到384
                    kernel_size,
                    padding=(kernel_size - 1) // 2,
                    conv_cfg=conv_cfg,
                    norm_cfg=None,
                    act_cfg=act_cfg,
                    bias=bias))
        
        # 负责将outs的特征从inter_dim转成out_dim
        self.outs_mapper = nn.ModuleList()
        for i , in_channel in enumerate(in_channels):
            self.outs_mapper.append(
                ConvModule(
                    intermediate_dim,
                    out_channels,   # 全部调制到输出维度
                    kernel_size,
                    padding=(kernel_size - 1) // 2,
                    conv_cfg=conv_cfg,
                    norm_cfg=None,
                    act_cfg=act_cfg,
                    bias=bias))
        
        self.query_dim_mapper = DimMapper(
            input_dim = 384 , 
            hidden_dim = 512 ,
            output_dim = 256 
        )
        
        
        self.query_pos_dim_mapper = DimMapper(
            input_dim = 384 , 
            hidden_dim = 512 ,
            output_dim = 256 
        )
            
        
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
                        out_channels,
                        3,
                        stride=2,
                        padding=1,
                        conv_cfg=conv_cfg,
                        norm_cfg=norm_cfg,
                        act_cfg=act_cfg,
                        bias=bias))
        
        # aux queries define
        self.aux_query_embedding = nn.Embedding(num_aux_queries, intermediate_dim)
        nn.init.xavier_uniform_(self.aux_query_embedding.weight)
        # aux queries done
        
        # for refine feature
        self.cross_attn = nn.ModuleList() 
        self.cross_attn_norm = nn.ModuleList()
        self.ffns = nn.ModuleList()
        self.ffns_norm = nn.ModuleList()
        self.cross_attn2 = nn.ModuleList() 
        self.cross_attn_norm2 = nn.ModuleList()
        self.ffns2 = nn.ModuleList()
        self.ffns_norm2 = nn.ModuleList()
        # define done 
        
        
        # for aux query
        self.aux_cross_attn = nn.ModuleList() 
        self.aux_cross_attn_norm = nn.ModuleList()
        self.aux_cross_ffns = nn.ModuleList()
        self.aux_cross_ffns_norm = nn.ModuleList()
        self.aux_self_attn = nn.ModuleList() 
        self.aux_self_attn_norm = nn.ModuleList()
        self.aux_self_ffns = nn.ModuleList()
        self.aux_self_ffns_norm = nn.ModuleList()

        # 专门为aux query设置N层CA+SA
        for i in range(aux_layer):
            self.aux_cross_attn.append(MultiheadAttention(**cross_attn_cfg))
            self.aux_cross_attn_norm.append(build_norm_layer(norm_cfg, intermediate_dim)[1])
            self.aux_cross_ffns.append(FFN(**ffn_cfg))
            self.aux_cross_ffns_norm.append(build_norm_layer(norm_cfg, intermediate_dim)[1])
            self.aux_self_attn.append(MultiheadAttention(**cross_attn_cfg))
            self.aux_self_attn_norm.append(build_norm_layer(norm_cfg, intermediate_dim)[1])
            self.aux_self_ffns.append(FFN(**ffn_cfg))
            self.aux_self_ffns_norm.append(build_norm_layer(norm_cfg, intermediate_dim)[1])
        # define done 
        
        
        # refine feat by 2 CA/SA layers
        for i in range(len(in_channels)):
            self.cross_attn.append(MultiheadAttention(**cross_attn_cfg))
            self.cross_attn_norm.append(build_norm_layer(norm_cfg, intermediate_dim)[1])
            self.ffns.append(FFN(**ffn_cfg))
            self.ffns_norm.append(build_norm_layer(norm_cfg, intermediate_dim)[1])
            
            self.cross_attn2.append(MultiheadAttention(**cross_attn_cfg))
            self.cross_attn_norm2.append(build_norm_layer(norm_cfg, intermediate_dim)[1])
            self.ffns2.append(FFN(**ffn_cfg))
            self.ffns_norm2.append(build_norm_layer(norm_cfg, intermediate_dim)[1])
  
            

    def forward(self, inputs: List[Tuple[Tensor]]) -> Tuple[Tensor]:   # 生成和rgb（t）一样大小的二值mask，然后进行相乘 在空间维度上进行拼接
        """Forward function."""
        assert len(inputs[0]) == len(self.convs)  # 这个断言无论对健全模态还是缺失模态都适用
        
        keep = False
        bs = inputs[0][0].shape[0]
        if len(inputs) == 2 :  # 说明传递过来的是[[rgb的四个阶段特征], [t的四个阶段特征]] 
            keep = True 
            tmp = []
            for rgb_feature, t_feature in zip(inputs[0], inputs[1]):
                # 按照bs通道concat
                tmp.append(torch.cat([rgb_feature , t_feature] , dim = 0))  # size : 2 * bs , c , h , w 
            inputs = tmp 
        else : 
            inputs = inputs[0]
        # 执行对应尺寸的conv
        outs = [self.convs[i](inputs[i]) for i in range(len(inputs))]
        

        c = outs[0].shape[1]  # 已经通过channel mapper调整成相同的c  随便取一个feat看一下c是多少就完了
        
        
        # # 准备aux queries 
        aux_query_pos = self.aux_query_embedding.weight # bs,N,dim 
        aux_query_pos = aux_query_pos.unsqueeze(0).repeat(bs,1,1) # bs,N,dim  
        # define aux_query done 
        aux_query = torch.zeros_like(aux_query_pos) 
    
        
        if keep :  # 切分feat, 执行CA
            # 提取outs中每一个元素的前bs的tensor  每一个tensor形状为bs,c,h,w  一共四个  均是来自RGB模态的
            # 对这四个模态平展  用aux query疯狂询问
            
            # 首先是对VIS
            lvl_pos_embeds = []
            for lvl , feat in enumerate(outs) :
                feat = feat[:bs,:,:,:] # 只提取前bs个tensor
                pos_embed = self.positional_encoding(mask=None, input=feat).view(bs , c, -1).permute(0, 2, 1)
                pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)
                lvl_pos_embeds.append(pos_embed)
            lvl_pos_embed_flatten = torch.cat(lvl_pos_embeds, 1)
            
            
            flattened_vis = [v[:bs].reshape(bs,c,-1).transpose(1,2).contiguous() for v in outs]
            flattened_vis = torch.cat(flattened_vis , dim=1)
            
            
            aux_query_vis = aux_query[:, : self.num_aux_queries // 2 , :]  # 取前一半的aux query对vis进行充分访问
            aux_query_pos_vis = aux_query_pos[: , : self.num_aux_queries // 2 , :]
            # 再加上一层模态PE 
            aux_query_pos_vis = aux_query_pos_vis + sine_positional_encoding_1d(  self.num_aux_queries // 2 , c, bs  ).to(device=aux_query_pos.device)
            # 让aux query直接对四层展开的特征进行CA访问，并进行一次SA
            for layer in range(len(self.aux_cross_attn)):
                aux_query_vis = self.aux_cross_attn[layer](
                    query=aux_query_vis,
                    key=flattened_vis,
                    value=flattened_vis,
                    query_pos=aux_query_pos_vis,
                    key_pos=lvl_pos_embed_flatten,
                    attn_mask=None,
                    key_padding_mask=None) 
                aux_query_vis = self.aux_cross_attn_norm[layer](aux_query_vis)
                aux_query_vis = self.aux_cross_ffns[layer](aux_query_vis)
                aux_query_vis = self.aux_cross_ffns_norm[layer](aux_query_vis) 

                aux_query_vis = self.aux_self_attn[layer](
                    query=aux_query_vis,
                    key=aux_query_vis,
                    value=aux_query_vis,
                    query_pos=aux_query_pos_vis,
                    key_pos=aux_query_pos_vis,
                    attn_mask=None,
                    key_padding_mask=None) 
                aux_query_vis = self.aux_self_attn_norm[layer](aux_query_vis)
                aux_query_vis = self.aux_self_ffns[layer](aux_query_vis)
                aux_query_vis = self.aux_self_ffns_norm[layer](aux_query_vis) 
            
            # 然后是TIR     
            lvl_pos_embeds = []
            for lvl , feat in enumerate(outs) :
                feat = feat[bs:,:,:,:] # 只提取后bs个tensor
                pos_embed = self.positional_encoding(mask=None, input=feat).view(bs , c, -1).permute(0, 2, 1)
                pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)
                lvl_pos_embeds.append(pos_embed)
            lvl_pos_embed_flatten = torch.cat(lvl_pos_embeds, 1)
            
            
            flattened_tir = [tir[bs:].reshape(bs,c,-1).transpose(1,2).contiguous() for tir in outs]
            flattened_tir = torch.cat(flattened_tir , dim=1)
            
            
            aux_query_tir = aux_query[:, self.num_aux_queries // 2 : , :]  # 取后一半的aux query对tir进行充分访问
            aux_query_pos_tir = aux_query_pos[: ,  self.num_aux_queries // 2 :  , :]
            # 再加上一层模态PE 
            aux_query_pos_tir = aux_query_pos_tir + sine_positional_encoding_1d(  self.num_aux_queries // 2 , c, bs  ).to(device=aux_query_pos.device)
            # 让aux query直接对四层展开的特征进行CA访问，并进行一次SA
            for layer in range(len(self.aux_cross_attn)):
                aux_query_tir = self.aux_cross_attn[layer](
                    query=aux_query_tir,
                    key=flattened_tir,
                    value=flattened_tir,
                    query_pos=aux_query_pos_tir,
                    key_pos=lvl_pos_embed_flatten,
                    attn_mask=None,
                    key_padding_mask=None) 
                aux_query_tir = self.aux_cross_attn_norm[layer](aux_query_tir)
                aux_query_tir = self.aux_cross_ffns[layer](aux_query_tir)
                aux_query_tir = self.aux_cross_ffns_norm[layer](aux_query_tir) 

                aux_query_tir = self.aux_self_attn[layer](
                    query=aux_query_tir,
                    key=aux_query_tir,
                    value=aux_query_tir,
                    query_pos=aux_query_pos_tir,
                    key_pos=aux_query_pos_tir,
                    attn_mask=None,
                    key_padding_mask=None) 
                aux_query_tir = self.aux_self_attn_norm[layer](aux_query_tir)
                aux_query_tir = self.aux_self_ffns[layer](aux_query_tir)
                aux_query_tir = self.aux_self_ffns_norm[layer](aux_query_tir) 
            # AUX合并
            aux_query = torch.cat([aux_query_vis, aux_query_tir] , dim = 1) 
            aux_query_pos = torch.cat([aux_query_pos_vis, aux_query_pos_tir] , dim=1)
            # AUX 处理完毕
            
            # 除了第一层，其余的feat在bs互异堆叠  执行CA
            for i in range(1, len(outs)) :
                q = outs[i]   # rgb在前，t在后  shape:2*bs,c,h,w
                # 先将out沿着bs切分
                x , y = torch.split(outs[i] , bs , dim=0)
                kv = torch.cat([y,x],dim=0)
                # 然后将out1,out2(2*bs,c,h,w)分别展开成2*bs, h * w , c
                feat_shape = outs[i].shape[2:]  # h,w
                
                q = q.view(-1, c , feat_shape[0] * feat_shape[1]).permute(0, 2, 1).contiguous()  # 2 * bs, h*w , c  
                kv = kv.view(-1, c , feat_shape[0] * feat_shape[1]).permute(0, 2, 1).contiguous() # 2 * bs, h*w , c  
                
                q = self.cross_attn[i](
                    query=q,
                    key=kv,
                    value=kv,
                    query_pos=None,
                    key_pos=None,
                    attn_mask=None,
                    key_padding_mask=None) # identity==None 那么自带残差连接
                q = self.cross_attn_norm[i](q)
                q = self.ffns[i](q) 
                q = self.ffns_norm[i](q) 
                
                # add another layer 
                q = self.cross_attn2[i](
                    query=q,
                    key=kv,
                    value=kv,
                    query_pos=None,
                    key_pos=None,
                    attn_mask=None,
                    key_padding_mask=None) # identity==None 那么自带残差连接
                q = self.cross_attn_norm2[i](q)
                q = self.ffns2[i](q) 
                q = self.ffns_norm2[i](q) 
                
                q = q[:bs] + q[bs:]   #  bs , h * w , c 
                
                outs[i] = q.view(-1, feat_shape[0] , feat_shape[1] , c).permute(0, 3 ,1, 2).contiguous() #  bs , c , h , w 
                
            # outs的outs[0] 需要outs[-1] 指导
            # 将outs[0]直接充当kv
            kv = outs[0]  # 2*bs,c,h,w
            q = torch.cat([outs[-1] , outs[-1]] , dim = 0)  #2*bs,c,h,w
            q_hw_shape = q.shape[2:] 
            kv_hw_shape = kv.shape[2:]
            
            q = q.view(-1, c , q_hw_shape[0] * q_hw_shape[1]).permute(0, 2, 1).contiguous()  # 2 * bs, h*w , c 
            kv = kv.view(-1, c , kv_hw_shape[0] * kv_hw_shape[1]).permute(0, 2, 1).contiguous() # 2 * bs, h*w , c
            
            q = self.cross_attn[0](
                query=q,
                key=kv,
                value=kv,
                query_pos=None,
                key_pos=None,
                attn_mask=None,
                key_padding_mask=None) 
            q = self.cross_attn_norm[0](q)
            q = self.ffns[0](q) 
            q = self.ffns_norm[0](q) 
            
            # add another layer
            q = self.cross_attn2[0](
                query=q,
                key=kv,
                value=kv,
                query_pos=None,
                key_pos=None,
                attn_mask=None,
                key_padding_mask=None) # identity==None 那么自带残差连接
            q = self.cross_attn_norm2[0](q)
            q = self.ffns2[0](q) 
            q = self.ffns_norm2[0](q) 
            
            
            q = q.view(-1, q_hw_shape[0] , q_hw_shape[1] , c).permute(0, 3 ,1, 2).contiguous()  #  2 * bs , c , h , w 
            # 然后q双线性插值成outs[0]的hw
            q = nn.functional.interpolate(q , size = kv_hw_shape , mode="bilinear") #  2 * bs , c , kv_h , kv_w
            outs[0] = q * outs[0] + outs[0]  # (2 * bs , c , kv_h , kv_w)  * (2 * bs , c , kv_h , kv_w)  +  (2 * bs , c , kv_h , kv_w)
            outs[0] = outs[0][:bs] + outs[0][bs:] # bs , c , kv_h , kv_w 
            
        else : 
            
            lvl_pos_embeds = []
            for lvl , feat in enumerate(outs) :
                pos_embed = self.positional_encoding(mask=None, input=feat).view(bs , c, -1).permute(0, 2, 1)
                pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)
                lvl_pos_embeds.append(pos_embed)
            lvl_pos_embed_flatten = torch.cat(lvl_pos_embeds, 1)
            
            flattened_x = [x.reshape(bs,c,-1).transpose(1,2).contiguous() for x in outs]
            flattened_x = torch.cat(flattened_x , dim=1)
            

            # 让aux query直接对四层展开的特征进行CA访问，并进行一次SA
            for layer in range(len(self.aux_cross_attn)):
                aux_query = self.aux_cross_attn[layer](
                    query=aux_query,
                    key=flattened_x,
                    value=flattened_x,
                    query_pos=aux_query_pos,
                    key_pos=lvl_pos_embed_flatten,
                    attn_mask=None,
                    key_padding_mask=None) 
                aux_query = self.aux_cross_attn_norm[layer](aux_query)
                aux_query = self.aux_cross_ffns[layer](aux_query)
                aux_query = self.aux_cross_ffns_norm[layer](aux_query) 

                aux_query = self.aux_self_attn[layer](
                    query=aux_query,
                    key=aux_query,
                    value=aux_query,
                    query_pos=aux_query_pos,
                    key_pos=aux_query_pos,
                    attn_mask=None,
                    key_padding_mask=None) 
                aux_query = self.aux_self_attn_norm[layer](aux_query)
                aux_query = self.aux_self_ffns[layer](aux_query)
                aux_query = self.aux_self_ffns_norm[layer](aux_query) 

            
            # 执行SA
            for i in range(1,len(outs)) :
                q = outs[i] # bs,c,h,w
                feat_shape = q.shape[2:] # h , w
                c= q.shape[1]                
                q = q.view(-1, c , feat_shape[0] * feat_shape[1]).permute(0, 2, 1).contiguous()
                
                q = self.cross_attn[i](  # 执行的SA
                    query=q,
                    key=q,
                    value=q,
                    query_pos=None,
                    key_pos=None,
                    attn_mask=None,
                    key_padding_mask=None)
                q = self.cross_attn_norm[i](q)
                q = self.ffns[i](q) 
                q = self.ffns_norm[i](q) 
                
                # add another layer 
                q = self.cross_attn2[i](
                    query=q,
                    key=q,
                    value=q,
                    query_pos=None,
                    key_pos=None,
                    attn_mask=None,
                    key_padding_mask=None) # identity==None 那么自带残差连接
                q = self.cross_attn_norm2[i](q)
                q = self.ffns2[i](q) 
                q = self.ffns_norm2[i](q) 
                
                outs[i] = q.view(-1, feat_shape[0] , feat_shape[1] , c).permute(0, 3 ,1, 2).contiguous()
    
            # 将outs[0]直接充当kv
            kv = outs[0]  # bs,c,h,w
            q = outs[-1]  # bs,c,h,w  最后一级特征指导第一级特征参与计算图
            q_hw_shape = q.shape[2:] 
            kv_hw_shape = kv.shape[2:]
            
            q = q.view(-1, c , q_hw_shape[0] * q_hw_shape[1]).permute(0, 2, 1).contiguous()  #  bs, h*w , c
            kv = kv.view(-1, c , kv_hw_shape[0] * kv_hw_shape[1]).permute(0, 2, 1).contiguous() #  bs, h*w , c
            
            q = self.cross_attn[0](
                query=q,
                key=kv,
                value=kv,
                query_pos=None,
                key_pos=None,
                attn_mask=None,
                key_padding_mask=None) 
            q = self.cross_attn_norm[0](q)
            q = self.ffns[0](q)
            q = self.ffns_norm[0](q) 
            
            # add another layer
            q = self.cross_attn2[0](
                query=q,
                key=kv,
                value=kv,
                query_pos=None,
                key_pos=None,
                attn_mask=None,
                key_padding_mask=None) # identity==None 那么自带残差连接
            q = self.cross_attn_norm2[0](q)
            q = self.ffns2[0](q) 
            q = self.ffns_norm2[0](q) 
            

 
            q = q.view(-1, q_hw_shape[0] , q_hw_shape[1] , c).permute(0, 3 ,1, 2).contiguous()  # bs , c , h , w 
            # 然后q双线性插值成outs[0]的hw
            q = nn.functional.interpolate(q , size = kv_hw_shape , mode="bilinear") #   bs , c , kv_h , kv_w
            outs[0] = q * outs[0] + outs[0]  # (bs , c , kv_h , kv_w)  * (bs , c , kv_h , kv_w)  +  (bs , c , kv_h , kv_w)

        # out the loop 
        # aux_query_pos = aux_query_pos + sine_positional_encoding_1d( self.num_aux_queries , c, bs  ).to(device=aux_query_pos.device)

        '''
        neck的核心操作都在dim=384上完成
        最终outs特征和aux query以及aux query pos都会投射到256上
        '''        
        outs = [self.outs_mapper[i](outs[i]) for i in range(len(outs))]

        aux_query = self.query_dim_mapper(aux_query)
        aux_query_pos = self.query_pos_dim_mapper(aux_query_pos) + sine_positional_encoding_1d( self.num_aux_queries , self.out_channels , bs , temperature = 20000  ).to(device=aux_query_pos.device)
        
        return tuple(outs) , aux_query , aux_query_pos
    
    


def sine_positional_encoding_1d(num_queries, embedding_dim, batch_size=1, temperature=10000):
    # 创建位置索引
    position = torch.arange(num_queries, dtype=torch.float32).unsqueeze(1)  # [num_queries, 1]
    # 定义频率维度
    dim_t = torch.arange(embedding_dim // 2, dtype=torch.float32)
    dim_t = temperature ** (2 * dim_t / embedding_dim)

    # 生成 sin 和 cos 编码
    pos = position / dim_t  # [num_queries, embedding_dim//2]
    pos = torch.stack((pos.sin(), pos.cos()), dim=2).flatten(1)  # [num_queries, embedding_dim]

    # 扩展到批次维度
    pos = pos.unsqueeze(0).expand(batch_size, -1, -1)  # [batch_size, num_queries, embedding_dim]
    return pos
    
'''
history code
       # 对这些query进行四等份切分
        # aux_query_pos = list(torch.chunk(aux_query_pos,4,dim=1)) # [(bs,100,256) * 4]
        # aux_query = [torch.zeros_like(q_pos) for q_pos in aux_query_pos] # [(bs,100,256) * 4]
        # for layer in range(len(self.aux_cross_attn)):
            
            # for lvl in range(len(outs)) :
            #     kv = outs[lvl]
            #     kv_hw_shape = kv.shape[2:]
            #     c = kv.shape[1]
            #     kv = kv.view(-1,c,kv_hw_shape[0]*kv_hw_shape[1]).permute(0,2,1)
            #     aux_query[lvl] = self.aux_cross_attn[layer](
            #         query=aux_query[lvl],
            #         key=kv,
            #         value=kv,
            #         query_pos=aux_query_pos[lvl],
            #         key_pos=None,
            #         attn_mask=None,
            #         key_padding_mask=None) 
            #     aux_query[lvl] = self.aux_cross_attn_norm[layer](aux_query[lvl])
            #     aux_query[lvl] = self.aux_cross_ffns[layer](aux_query[lvl])
            #     aux_query[lvl] = self.aux_cross_ffns_norm[layer](aux_query[lvl]) 

            # SA前变形
            # aux_query_pos = torch.cat(aux_query_pos , dim=0) # 4*bs,100,256
            # aux_query = torch.cat(aux_query , dim=0) # 4*bs,100,256
            # # 变形done
            # aux_query = self.aux_self_attn[layer](
            #     query=aux_query,
            #     key=aux_query,
            #     value=aux_query,
            #     query_pos=aux_query_pos,
            #     key_pos=None,
            #     attn_mask=None,
            #     key_padding_mask=None) 
            # aux_query = self.aux_self_attn_norm[layer](aux_query)
            # aux_query = self.aux_self_ffns[layer](aux_query)
            # aux_query = self.aux_self_ffns_norm[layer](aux_query) 

            # SA后变形回去
            # aux_query_pos = list(torch.chunk(aux_query_pos,4,dim=0)) # [(bs,100,256) * 4]
            # aux_query = list(torch.chunk(aux_query,4,dim=0)) # [(bs,100,256) * 4]
        # 最后对aux query进行变形
        # aux_query = torch.cat(aux_query , dim=1) # bs,400,256
'''