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
class RGBT_ModalityAgnosticFusionAux2(BaseModule):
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
        num_aux_queries : int  = 600 , 
        group_num : int = 20 , 
        query_per_group : int = 30 ,
        aux_layer : int = 6 , 
        fusion_layer : int = 2 , 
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
        self.group_num = group_num
        self.query_per_group = query_per_group
        assert self.query_per_group * self.group_num == self.num_aux_queries , "query_per_group * group_num != num_aux_queries"
        self.fusion_layer = fusion_layer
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
            self.aux_self_attn.append(MultiheadAttention(**cross_attn_cfg))
            self.aux_self_attn_norm.append(build_norm_layer(norm_cfg, intermediate_dim)[1])
            self.aux_cross_attn.append(MultiheadAttention(**cross_attn_cfg))
            self.aux_cross_attn_norm.append(build_norm_layer(norm_cfg, intermediate_dim)[1])
            self.aux_cross_ffns.append(FFN(**ffn_cfg))
            self.aux_cross_ffns_norm.append(build_norm_layer(norm_cfg, intermediate_dim)[1])
        # define done 
        
        
        # fusion feat 
        for feat_lvl in range(1,len(in_channels)):  # 最低级特征不处理
            cross_attn = nn.ModuleList() 
            cross_attn_norm = nn.ModuleList()
            ffns = nn.ModuleList()
            ffns_norm = nn.ModuleList()
            for layer in range(self.fusion_layer) : 
                cross_attn.append(MultiheadAttention(**cross_attn_cfg))
                cross_attn_norm.append(build_norm_layer(norm_cfg, intermediate_dim)[1])
                ffns.append(FFN(**ffn_cfg))
                ffns_norm.append(build_norm_layer(norm_cfg, intermediate_dim)[1])
            self.cross_attn.append(cross_attn)
            self.cross_attn_norm.append(cross_attn_norm)
            self.ffns.append(ffns)
            self.ffns_norm.append(ffns_norm)
          

            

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
            
            # only for VIS
            lvl_pos_embeds = []
            for lvl , feat in enumerate(outs) :
                feat = feat[:bs,:,:,:] # 只提取前bs个tensor
                pos_embed = self.positional_encoding(mask=None, input=feat).view(bs , c, -1).permute(0, 2, 1)
                pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)
                lvl_pos_embeds.append(pos_embed)
            lvl_pos_embed_flatten = torch.cat(lvl_pos_embeds, 1)
            
            
            flattened_vis = [v[:bs].reshape(bs,c,-1).transpose(1,2).contiguous() for v in outs]
            flattened_vis = torch.cat(flattened_vis , dim=1)
            
    
            # 让aux query直接对四层展开的特征进行抽取
            for layer in range(len(self.aux_cross_attn)):
                # 此时 auxq的形状是 bs,num_auxq,dim 
                # 需要变成 group * bs , num_auxq // group , dim  让这些auxq相互不可见  group可以通过self.group_num访问
                aux_query = aux_query.view(-1 , self.query_per_group , self.intermediate_dim)
                aux_query_pos = aux_query_pos.view( -1  , self.query_per_group , self.intermediate_dim)
                
                aux_query = self.aux_self_attn[layer](
                    query=aux_query,
                    key=aux_query,
                    value=aux_query,
                    query_pos=aux_query_pos,
                    key_pos=aux_query_pos,
                    attn_mask=None,
                    key_padding_mask=None) 
                
                aux_query = aux_query.view(bs , -1, self.intermediate_dim)
                aux_query_pos = aux_query_pos.view(bs , -1 , self.intermediate_dim)
                # 从 group * bs , num_auxq // group , dim -> bs, num_auxq , dim 
                
                aux_query = self.aux_self_attn_norm[layer](aux_query)
                
                aux_query = self.aux_cross_attn[layer](
                    query=aux_query,
                    key=flattened_vis,
                    value=flattened_vis,
                    query_pos=aux_query_pos,
                    key_pos=lvl_pos_embed_flatten,
                    attn_mask=None,
                    key_padding_mask=None) 
                
                aux_query = self.aux_cross_attn_norm[layer](aux_query)
                
                aux_query = self.aux_cross_ffns[layer](aux_query)
                aux_query = self.aux_cross_ffns_norm[layer](aux_query) 

                
            
            # AUX 处理完毕
            
            # 除了第一层，其余的feat在bs互异堆叠  执行CA
            for lvl in range(1, len(outs)) :
                q = outs[lvl]   # rgb在前，t在后  shape:2*bs,c,h,w
                # 先将out沿着bs切分
                x , y = torch.split(outs[lvl] , bs , dim=0)
                kv = torch.cat([y,x],dim=0)
                # 然后将out1,out2(2*bs,c,h,w)分别展开成2*bs, h * w , c
                feat_shape = outs[lvl].shape[2:]  # h,w
                
                q = q.view(-1, c , feat_shape[0] * feat_shape[1]).permute(0, 2, 1).contiguous()  # 2 * bs, h*w , c  
                kv = kv.view(-1, c , feat_shape[0] * feat_shape[1]).permute(0, 2, 1).contiguous() # 2 * bs, h*w , c  
                
   
                for layer in range(self.fusion_layer) : 
                    q = self.cross_attn[lvl-1][layer](
                        query=q,
                        key=kv,
                        value=kv,
                        query_pos=None,
                        key_pos=None,
                        attn_mask=None,
                        key_padding_mask=None) # identity==None 那么自带残差连接
                    q = self.cross_attn_norm[lvl-1][layer](q)
                    q = self.ffns[lvl-1][layer](q) 
                    q = self.ffns_norm[lvl-1][layer](q) 
                    
                q = q[:bs] + q[bs:]   #  bs , h * w , c 
                    
                outs[lvl] = q.view(-1, feat_shape[0] , feat_shape[1] , c).permute(0, 3 ,1, 2).contiguous() #  bs , c , h , w 
                
            # outs的outs[0] 只保留vis
          
            outs[0] = outs[0][:bs]  # bs , c , h , w 
            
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
                
                # 开始变形
                aux_query = aux_query.view(-1 , self.query_per_group , self.intermediate_dim)
                aux_query_pos = aux_query_pos.view( -1  , self.query_per_group , self.intermediate_dim)
                
                aux_query = self.aux_self_attn[layer](
                    query=aux_query,
                    key=aux_query,
                    value=aux_query,
                    query_pos=aux_query_pos,
                    key_pos=aux_query_pos,
                    attn_mask=None,
                    key_padding_mask=None) 
                
                aux_query = aux_query.view(bs , -1, self.intermediate_dim)
                aux_query_pos = aux_query_pos.view(bs , -1 , self.intermediate_dim)
                
                # 恢复形状
                aux_query = self.aux_self_attn_norm[layer](aux_query)
                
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

                
            # aux done
            
            # 执行SA
            for lvl in range(1,len(outs)) :
                q = outs[lvl] # bs,c,h,w
                feat_shape = q.shape[2:] # h , w           
                q = q.view(-1, c , feat_shape[0] * feat_shape[1]).permute(0, 2, 1).contiguous()
                
                for layer in range(self.fusion_layer) : 
                    q = self.cross_attn[lvl-1][layer](
                        query=q,
                        key=q,
                        value=q,
                        query_pos=None,
                        key_pos=None,
                        attn_mask=None,
                        key_padding_mask=None) # identity==None 那么自带残差连接
                    q = self.cross_attn_norm[lvl-1][layer](q)
                    q = self.ffns[lvl-1][layer](q) 
                    q = self.ffns_norm[lvl-1][layer](q) 
                
                outs[lvl] = q.view(-1, feat_shape[0] , feat_shape[1] , c).permute(0, 3 ,1, 2).contiguous()
    
            # outs[0]由于token过多所以不参与计算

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