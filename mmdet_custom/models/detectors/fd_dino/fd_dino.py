# Copyright (c) OpenMMLab. All rights reserved.
import random
from typing import Dict, Optional, Tuple , List , Union
import copy
from requests import head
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
from mmdet.models.dense_heads import ATSSHead
from mmengine.runner.checkpoint import CheckpointLoader , load_state_dict
from collections import OrderedDict
from mmengine.utils import is_list_of
import numpy as np
from .utils import *
from .rgbt_dino_layers import (
    Fusion_DinoTransformerDecoder ,
    Uni_DinoTransformerDecoder,
    Uni_DeformableDetrTransformerEncoder, # 返回三个memory,01-23-45
    # Aux_DeformableDetrTransformerEncoder, # 接收3个detach的memeory,独立处理
    FeedForward , 
)
from mmdet.models.layers import (
    DeformableDetrTransformerEncoder,
    SinePositionalEncoding ,
    DinoTransformerDecoder,
)

@MODELS.register_module()
class FD_DINO(DINO):
    
    def __init__(self, *args,**kwargs) -> None:  
        super().__init__(*args, **kwargs)
        
    
    def _init_layers(self) -> None:
        self.shared_head = False 
        self.dyn_loss_weight = False 
        self.positional_encoding = SinePositionalEncoding(
            **self.positional_encoding)
        
        # aux encoder 暂时直接利用encoder配置进行构建
        # self.aux_encoder = copy.deepcopy(self.encoder)
        # self.aux_encoder = Aux_DeformableDetrTransformerEncoder(**self.aux_encoder) # 内部是交叉注意力
        # fusion decoder 定义
        self.fusion_decoder = copy.deepcopy(self.decoder)
        self.fusion_decoder['layer_cfg']['cross_attn_cfg']['num_levels'] *= 2 
        self.fusion_decoder = Fusion_DinoTransformerDecoder(**self.fusion_decoder) # 考虑使用自定义的解码器
        # 单模设计
        self.encoder = Uni_DeformableDetrTransformerEncoder(**self.encoder)  # 保持名字不动 方便pretrain初始化
        self.decoder = Uni_DinoTransformerDecoder(**self.decoder)    # 保持名字不动 方便pretrain初始化
        
        self.embed_dims = self.encoder.embed_dims
        self.query_embedding = nn.Embedding(self.num_queries, self.embed_dims)
        
        # -----------  recover 
        self.fusion_query_embedding = nn.Embedding(self.num_queries, self.embed_dims)
        # fusion head 
        if not self.shared_head:
            self.fusion_bbox_head = copy.deepcopy(self.bbox_head)  # 融合检测头结构和单模检测结构一致
        # -----------  recover 
        
        # NOTE In DINO, the query_embedding only contains content
        # queries, while in Deformable DETR, the query_embedding
        # contains both content and spatial queries, and in DETR,
        # it only contains spatial queries.

        num_feats = self.positional_encoding.num_feats
        assert num_feats * 2 == self.embed_dims, \
            f'embed_dims should be exactly 2 times of num_feats. ' \
            f'Found {self.embed_dims} and {num_feats}.'

        # 单模态
        self.level_embed = nn.Parameter(
            torch.Tensor(self.num_feature_levels, self.embed_dims))
        self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dims)
        
        # fusion  
        self.fusion_memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.fusion_memory_trans_norm = nn.LayerNorm(self.embed_dims)

        if self.dyn_loss_weight :
            self.task2loss = {
                "vis" : "vis_weighted_loss" , 
                "ir" : 'ir_weighted_loss', 
                "fusion" : 'fusion_weighted_loss' , 
            }
            # ------------------- 高权重组 (W_init = 2.0) -------------------
            # Vis 和 IR 任务（单模态任务通常需要更高的关注度）
            LOG_2 = np.log(2.0)
            LOG_4 = np.log(4.0)
            INIT_VIS_IR = -torch.tensor(LOG_4, dtype=torch.float32) # -ln(4) approx -1.386
            self.log_var_v = nn.Parameter(INIT_VIS_IR.clone(), requires_grad=True)
            self.log_var_i = nn.Parameter(INIT_VIS_IR.clone(), requires_grad=True)

            # ------------------- 标准权重组 (W_init = 1.0) -------------------
            # Fusion 任务（通常已经是最优的，无需特别加强）
            INIT_FUSION = -torch.tensor(LOG_2, dtype=torch.float32) # -ln(2) approx -0.693
            self.log_var_f = nn.Parameter(INIT_FUSION.clone(), requires_grad=True)
                    
    # ----------------  loss  begin  -------------
    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            batch_inputs (Tensor): Input images of shape (bs, dim, H, W).
                These should usually be mean centered and std scaled.
            batch_data_samples (List[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.

        Returns:
            dict: A dictionary of loss components
        """
        img_feats = self.extract_feat(batch_inputs)
        head_inputs_dict = self.forward_transformer(img_feats,
                                                    batch_data_samples)
        if  self.shared_head:  # shared情况无法对各个模态分配损失的权重
            losses = self.bbox_head.loss(
                **head_inputs_dict, batch_data_samples=batch_data_samples * 3)  
        elif not self.dyn_loss_weight : # 不共享头也不动态损失
            uni_head_inputs_dict , fusion_head_inputs_dict = head_inputs_dict
            losses =  self.bbox_head.loss(
                **uni_head_inputs_dict, batch_data_samples=batch_data_samples * 2)  
            fusion_losses =  self.fusion_bbox_head.loss(
                **fusion_head_inputs_dict, batch_data_samples=batch_data_samples)  
            fusion_losses = {f"fusion_{k}": v for k, v in fusion_losses.items()}
            losses.update(fusion_losses)
            
        elif not self.shared_head and self.dyn_loss_weight :
            
            uni_head_inputs_dict , fusion_head_inputs_dict = head_inputs_dict
            vis_head_inputs_dict , ir_head_inputs_dict = split_batch_dict_by_modality(
                uni_head_inputs_dict, batch_size=img_feats[0][0].shape[0], num_modalities=2
            ) 
            
            # 1. 计算原始损失 (字典)
            v_losses_raw = self.bbox_head.loss(**vis_head_inputs_dict, batch_data_samples=batch_data_samples)  
            i_losses_raw = self.bbox_head.loss(**ir_head_inputs_dict, batch_data_samples=batch_data_samples) 
            f_losses_raw = self.fusion_bbox_head.loss(**fusion_head_inputs_dict, batch_data_samples=batch_data_samples) 
            
            # 2. 计算每个任务的标量总损失
            L_v_total = sum(_loss.mean() for name, _loss in v_losses_raw.items() if 'loss' in name)
            L_i_total = sum(_loss.mean() for name, _loss in i_losses_raw.items() if 'loss' in name)
            L_f_total = sum(_loss.mean() for name, _loss in f_losses_raw.items() if 'loss' in name)
            
            # 3. 计算加权损失 (这些将用于反向传播)
            L_v_weighted = (L_v_total * torch.exp(-self.log_var_v) * 0.5) + (self.log_var_v * 0.5) 
            L_i_weighted = (L_i_total * torch.exp(-self.log_var_i) * 0.5) + (self.log_var_i * 0.5) 
            L_f_weighted = (L_f_total * torch.exp(-self.log_var_f) * 0.5) + (self.log_var_f * 0.5)
            
            # 4. 构建 losses 字典 (用于 parse_losses)
            losses = dict()
            
            # a) 放入加权损失 (用于反向传播)
            # 我们使用包含 'loss' 的键名，以便新的 parse_losses 识别
            losses[self.task2loss['vis']] = L_v_weighted
            losses[self.task2loss['ir']] = L_i_weighted
            losses[self.task2loss['fusion']] = L_f_weighted

            # b) 放入原始损失项 (用于日志记录)
            # 我们重命名键名，移除 'loss'，防止被计入总和
            for k, v in v_losses_raw.items():
                losses[f"log_raw_vis_{k.replace('loss_', '')}"] = v.detach()
            for k, v in i_losses_raw.items():
                losses[f"log_raw_ir_{k.replace('loss_', '')}"] = v.detach()
            for k, v in f_losses_raw.items():
                losses[f"log_raw_fusion_{k.replace('loss_', '')}"] = v.detach()
                
            # c) 放入 log_var (用于日志记录)
            losses['log_var_v'] = self.log_var_v.detach()
            losses['log_var_i'] = self.log_var_i.detach()
            losses['log_var_f'] = self.log_var_f.detach()
            # ----------------------
            losses['log_v_weight'] = torch.exp(-self.log_var_v) * 0.5
            losses['log_i_weight'] = torch.exp(-self.log_var_i) * 0.5
            losses['log_f_weight'] = torch.exp(-self.log_var_f) * 0.5
        # ----------------  [修改结束]  ----------------
        return losses
    
    # ----------------  loss done  -------------
    def parse_losses(
        self, losses: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:


        log_vars = [] 
        for loss_name, loss_value in losses.items():
            if isinstance(loss_value, torch.Tensor):   # 日志型信息和损失型信息都会被计算mean并被记录到log_vars
                log_vars.append([loss_name, loss_value.mean()])
            elif is_list_of(loss_value, torch.Tensor):
                log_vars.append(
                    [loss_name,
                    sum(_loss.mean() for _loss in loss_value)])
            else:
                raise TypeError(
                    f'{loss_name} is not a tensor or list of tensors')
        # --- 核心修改开始 ---
        if self.dyn_loss_weight:
            backward_loss_keys = list(self.task2loss.values())
            tot_losses = [value for key, value in log_vars if key in backward_loss_keys]
            assert len(tot_losses) == 3, \
                f"动态加权开启，但未找到 3 个 'weighted_loss' 项, 找到了 {len(tot_losses)}"
            loss = sum(tot_losses)
        else:
            loss = sum(value for key, value in log_vars if 'loss' in key)
        # --- 核心修改结束 ---

        log_vars.insert(0, ['loss', loss.detach()])
        log_vars = OrderedDict(log_vars)  # type: ignore
        return loss, log_vars  # type: ignore
    
    
    # ----------------  predict begin -------------
    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.

        Args:
            batch_inputs (Tensor): Inputs, has shape (bs, dim, H, W).
            batch_data_samples (List[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.
            rescale (bool): Whether to rescale the results.
                Defaults to True.

        Returns:
            list[:obj:`DetDataSample`]: Detection results of the input images.
            Each DetDataSample usually contain 'pred_instances'. And the
            `pred_instances` usually contains following keys.

            - scores (Tensor): Classification scores, has a shape
              (num_instance, )
            - labels (Tensor): Labels of bboxes, has a shape
              (num_instances, ).
            - bboxes (Tensor): Has a shape (num_instances, 4),
              the last dimension 4 arrange as (x1, y1, x2, y2).
        """
        img_feats = self.extract_feat(batch_inputs)

        head_inputs_dict  = self.forward_transformer(img_feats,
                                                batch_data_samples)
        if  self.shared_head or len(img_feats) == 1: # 如果检测头共享或者当前是单模态
            results_list = self.bbox_head.predict(
                **head_inputs_dict,
                rescale=rescale,
                batch_data_samples=batch_data_samples)
        elif len(img_feats) == 2  :  # 不共享且是双模态
            results_list = self.fusion_bbox_head.predict(
                **head_inputs_dict,
                rescale=rescale,
                batch_data_samples=batch_data_samples)  
        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples
    # ---------------- predict done -------------
    
    
    
 
    def forward_transformer(
        self,
        img_feats: Tuple[Tensor],
        batch_data_samples: OptSampleList = None,
    ) -> Dict:
        """Forward process of Transformer.

        The forward procedure of the transformer is defined as:
        'pre_transformer' -> 'encoder' -> 'pre_decoder' -> 'decoder'
        More details can be found at `TransformerDetector.forward_transformer`
        in `mmdet/detector/base_detr.py`.
        The difference is that the ground truth in `batch_data_samples` is
        required for the `pre_decoder` to prepare the query of DINO.
        Additionally, DINO inherits the `pre_transformer` method and the
        `forward_encoder` method of DeformableDETR. More details about the
        two methods can be found in `mmdet/detector/deformable_detr.py`.

        Args:
            img_feats (tuple[Tensor]): Tuple of feature maps from neck. Each
                feature map has shape (bs, dim, H, W).
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.
                Defaults to None.

        Returns:
            dict: The dictionary of bbox_head function inputs, which always
            includes the `hidden_states` of the decoder output and may contain
            `references` including the initial and intermediate references.
        """
        encoder_inputs_dict, uni_decoder_inputs_dict = self.pre_transformer( 
            img_feats, batch_data_samples)
        fusion_decoder_inputs_dict = self.pre_fusion_transformer(
            img_feats, batch_data_samples)
        
        uni_encoder_outputs_dict , fusion_encoder_outputs_dict , modality_keep = self.forward_encoder(**encoder_inputs_dict) 
        if self.training : # uni_encoder_outputs_dict & fusion_encoder_outputs_dict 均非空
            
            # tmp_dec_in 是query&memory等
            
            tmp_uni_dec_in, uni_head_inputs_dict  = self.pre_uni_decoder(
            **uni_encoder_outputs_dict, batch_data_samples=batch_data_samples)
            tmp_fusion_dec_in, fusion_head_inputs_dict  = self.pre_fusion_decoder(
            **fusion_encoder_outputs_dict, batch_data_samples=batch_data_samples)

            fusion_decoder_inputs_dict.update(tmp_fusion_dec_in) 
            uni_decoder_inputs_dict.update(tmp_uni_dec_in)
            
            # 检查decoder input
            # for k , v in fusion_decoder_inputs_dict.items() : 
            #     if isinstance(v,torch.Tensor):
            #         print(k,v.shape)
            # print('--')
            # for k , v in uni_decoder_inputs_dict.items() : 
            #     if isinstance(v,torch.Tensor):
            #         print(k,v.shape)
            # exit()
            
            
            uni_decoder_outputs_dict = self.forward_uni_decoder(**uni_decoder_inputs_dict)
            uni_head_inputs_dict.update(uni_decoder_outputs_dict)
            fusion_decoder_outputs_dict = self.forward_fusion_decoder(**fusion_decoder_inputs_dict)
            fusion_head_inputs_dict.update(fusion_decoder_outputs_dict)
     
            
            if self.shared_head : # 如果共享头 返回一个dict
                head_inputs_dict = dict()
                for key in uni_head_inputs_dict.keys():
                    # print(key,type(uni_head_inputs_dict[key]))
                    if isinstance(uni_head_inputs_dict[key],dict): 
                        head_inputs_dict[key] = uni_head_inputs_dict[key]
                    elif isinstance(uni_head_inputs_dict[key],torch.Tensor): 
                        # print(uni_head_inputs_dict[key].shape)
                        if key == 'hidden_states' :
                            head_inputs_dict[key] = torch.cat([uni_head_inputs_dict[key], fusion_head_inputs_dict[key]], dim=1) # num_lvl, bs, num_feats, dim 
                        else :
                            head_inputs_dict[key] = torch.cat([uni_head_inputs_dict[key], fusion_head_inputs_dict[key]], dim=0) # bs, num_q , dim
                    elif isinstance(uni_head_inputs_dict[key],list): 
                        uni_list = uni_head_inputs_dict[key]
                        fusion_list = fusion_head_inputs_dict[key]
                        head_inputs_dict[key] = []
                        for i in range(len(uni_list)):
                            head_inputs_dict[key].append(torch.cat([uni_list[i], fusion_list[i]], dim=0))
                return head_inputs_dict
            else : # 不共享头 两个dict无需合并返回  推荐
                return uni_head_inputs_dict , fusion_head_inputs_dict 
        elif modality_keep : # inference & bi_modal 
            #  仅fusion_encoder_outputs_dict非空

            tmp_fusion_dec_in, fusion_head_inputs_dict  = self.pre_fusion_decoder(
            **fusion_encoder_outputs_dict, batch_data_samples=batch_data_samples)
            fusion_decoder_inputs_dict.update(tmp_fusion_dec_in) 
        
            
            fusion_decoder_outputs_dict = self.forward_fusion_decoder(**fusion_decoder_inputs_dict)
            fusion_head_inputs_dict.update(fusion_decoder_outputs_dict) 
            
            return fusion_head_inputs_dict
        else : # inference & uni_modal 
            tmp_uni_dec_in, uni_head_inputs_dict  = self.pre_uni_decoder(
            **uni_encoder_outputs_dict, batch_data_samples=batch_data_samples)
            
            uni_decoder_inputs_dict.update(tmp_uni_dec_in)
            
            
            uni_decoder_outputs_dict = self.forward_uni_decoder(**uni_decoder_inputs_dict)
            uni_head_inputs_dict.update(uni_decoder_outputs_dict)
            
            return uni_head_inputs_dict 


    # 转化并适配单双模态  如果是双模态则在bs拼接 单双模态信息需要向下传递
    def pre_transformer(
            self,
            mlvl_feats: List[List[Tensor]],  # 双光情况下装了两个模态的list  单光情况只有一个模态的list
            batch_data_samples: OptSampleList = None) -> Tuple[Dict]:
        """Process image features before feeding them to the transformer.

        The forward procedure of the transformer is defined as:
        'pre_transformer' -> 'encoder' -> 'pre_decoder' -> 'decoder'
        More details can be found at `TransformerDetector.forward_transformer`
        in `mmdet/detector/base_detr.py`.

        Args:
            mlvl_feats (tuple[Tensor]): Multi-level features that may have
                different resolutions, output from neck. Each feature has
                shape (bs, dim, h_lvl, w_lvl), where 'lvl' means 'layer'.
            batch_data_samples (list[:obj:`DetDataSample`], optional): The
                batch data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.
                Defaults to None.

        Returns:
            tuple[dict]: The first dict contains the inputs of encoder and the
            second dict contains the inputs of decoder.

            - encoder_inputs_dict (dict): The keyword args dictionary of
              `self.forward_encoder()`, which includes 'feat', 'feat_mask',
              and 'feat_pos'.
            - decoder_inputs_dict (dict): The keyword args dictionary of
              `self.forward_decoder()`, which includes 'memory_mask'.
        """
        # vis和ir在bs维度上合并在一起
        keep = False 
        if len(mlvl_feats) == 2 :
            keep = True
            mlvl_feats = [torch.cat([vis_feat,ir_feat],dim=0) for vis_feat,ir_feat in zip(mlvl_feats[0],mlvl_feats[1])] # 2bs,c,h,w 
            batch_data_samples = batch_data_samples * 2  # 2bs  vis和ir样本独立处理
        else :
            mlvl_feats = mlvl_feats[0]  # 1bs,c,h,w
        # 合并完毕
        
        batch_size = mlvl_feats[0].size(0)

        # construct binary masks for the transformer.
        assert batch_data_samples is not None
        batch_input_shape = batch_data_samples[0].batch_input_shape
        input_img_h, input_img_w = batch_input_shape
        img_shape_list = [sample.img_shape for sample in batch_data_samples]
        same_shape_flag = all([
            s[0] == input_img_h and s[1] == input_img_w for s in img_shape_list
        ])
        # support torch2onnx without feeding masks
        if torch.onnx.is_in_onnx_export() or same_shape_flag:
            mlvl_masks = []
            mlvl_pos_embeds = []
            for feat in mlvl_feats:
                mlvl_masks.append(None)
                mlvl_pos_embeds.append(
                    self.positional_encoding(None, input=feat))
        else:
            masks = mlvl_feats[0].new_ones(
                (batch_size, input_img_h, input_img_w))
            for img_id in range(batch_size):
                img_h, img_w = img_shape_list[img_id]
                masks[img_id, :img_h, :img_w] = 0
            # NOTE following the official DETR repo, non-zero
            # values representing ignored positions, while
            # zero values means valid positions.

            mlvl_masks = []
            mlvl_pos_embeds = []
            for feat in mlvl_feats:
                mlvl_masks.append(
                    F.interpolate(masks[None], size=feat.shape[-2:]).to(
                        torch.bool).squeeze(0))
                mlvl_pos_embeds.append(
                    self.positional_encoding(mlvl_masks[-1]))

        feat_flatten = []
        lvl_pos_embed_flatten = []
        mask_flatten = []
        spatial_shapes = []
        for lvl, (feat, mask, pos_embed) in enumerate(
                zip(mlvl_feats, mlvl_masks, mlvl_pos_embeds)):
            batch_size, c, h, w = feat.shape
            spatial_shape = torch._shape_as_tensor(feat)[2:].to(feat.device)
            # [bs, c, h_lvl, w_lvl] -> [bs, h_lvl*w_lvl, c]
            feat = feat.view(batch_size, c, -1).permute(0, 2, 1)
            pos_embed = pos_embed.view(batch_size, c, -1).permute(0, 2, 1)
            lvl_pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)
            # [bs, h_lvl, w_lvl] -> [bs, h_lvl*w_lvl]
            if mask is not None:
                mask = mask.flatten(1)

            feat_flatten.append(feat)
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            mask_flatten.append(mask)
            spatial_shapes.append(spatial_shape)

        # (bs, num_feat_points, dim)
        feat_flatten = torch.cat(feat_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        # (bs, num_feat_points), where num_feat_points = sum_lvl(h_lvl*w_lvl)
        if mask_flatten[0] is not None:
            mask_flatten = torch.cat(mask_flatten, 1)
        else:
            mask_flatten = None

        # (num_level, 2)
        spatial_shapes = torch.cat(spatial_shapes).view(-1, 2)
        level_start_index = torch.cat((
            spatial_shapes.new_zeros((1, )),  # (num_level)
            spatial_shapes.prod(1).cumsum(0)[:-1]))
        if mlvl_masks[0] is not None:
            valid_ratios = torch.stack(  # (bs, num_level, 2)
                [self.get_valid_ratio(m) for m in mlvl_masks], 1)
        else:
            valid_ratios = mlvl_feats[0].new_ones(batch_size, len(mlvl_feats),2)

        
        
        # 准备返回
        encoder_inputs_dict = dict(
            feat=feat_flatten,
            feat_mask=mask_flatten,
            feat_pos=lvl_pos_embed_flatten,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            modality_keep = keep,  # 模态信息需要向下传递  根据该条件是否启用aux enc和fusion decoder
        )
        decoder_inputs_dict = dict(
            memory_mask=mask_flatten,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
        )
        return encoder_inputs_dict, decoder_inputs_dict
    
    def pre_fusion_transformer(
            self,
            mlvl_feats: List[List[Tensor]],  # 双光情况下装了两个模态的list  单光情况只有一个模态的list
            batch_data_samples: OptSampleList = None) -> Tuple[Dict]:
        """Process image features before feeding them to the transformer.

        The forward procedure of the transformer is defined as:
        'pre_transformer' -> 'encoder' -> 'pre_decoder' -> 'decoder'
        More details can be found at `TransformerDetector.forward_transformer`
        in `mmdet/detector/base_detr.py`.

        Args:
            mlvl_feats (tuple[Tensor]): Multi-level features that may have
                different resolutions, output from neck. Each feature has
                shape (bs, dim, h_lvl, w_lvl), where 'lvl' means 'layer'.
            batch_data_samples (list[:obj:`DetDataSample`], optional): The
                batch data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.
                Defaults to None.

        Returns:
            tuple[dict]: The first dict contains the inputs of encoder and the
            second dict contains the inputs of decoder.

            - encoder_inputs_dict (dict): The keyword args dictionary of
              `self.forward_encoder()`, which includes 'feat', 'feat_mask',
              and 'feat_pos'.
            - decoder_inputs_dict (dict): The keyword args dictionary of
              `self.forward_decoder()`, which includes 'memory_mask'.
        """
        # vis和ir在bs维度上合并在一起
        keep = False 
        if len(mlvl_feats) == 2 :
            keep = True
            mlvl_feats = mlvl_feats[0] + mlvl_feats[1] # [(bs,c,h,w),()...]
        else :
            mlvl_feats = mlvl_feats[0]  # 1bs,c,h,w
        # 合并完毕
        
        batch_size = mlvl_feats[0].size(0)

        # construct binary masks for the transformer.
        # assert batch_data_samples is not None
        batch_input_shape = batch_data_samples[0].batch_input_shape
        input_img_h, input_img_w = batch_input_shape
        img_shape_list = [sample.img_shape for sample in batch_data_samples]
        same_shape_flag = all([
            s[0] == input_img_h and s[1] == input_img_w for s in img_shape_list
        ])
        # support torch2onnx without feeding masks
        if torch.onnx.is_in_onnx_export() or same_shape_flag:
            mlvl_masks = []
            mlvl_pos_embeds = []
            for feat in mlvl_feats:
                mlvl_masks.append(None)
                mlvl_pos_embeds.append(
                    self.positional_encoding(None, input=feat))
        else:
            masks = mlvl_feats[0].new_ones(
                (batch_size, input_img_h, input_img_w))
            for img_id in range(batch_size):
                img_h, img_w = img_shape_list[img_id]
                masks[img_id, :img_h, :img_w] = 0
            # NOTE following the official DETR repo, non-zero
            # values representing ignored positions, while
            # zero values means valid positions.

            mlvl_masks = []
            mlvl_pos_embeds = []
            for feat in mlvl_feats:
                mlvl_masks.append(
                    F.interpolate(masks[None], size=feat.shape[-2:]).to(
                        torch.bool).squeeze(0))
                mlvl_pos_embeds.append(
                    self.positional_encoding(mlvl_masks[-1]))

        # feat_flatten = []
        # lvl_pos_embed_flatten = []
        mask_flatten = []
        spatial_shapes = []
        for lvl, (feat, mask, pos_embed) in enumerate(
                zip(mlvl_feats, mlvl_masks, mlvl_pos_embeds)):
            # batch_size, c, h, w = feat.shape
            spatial_shape = torch._shape_as_tensor(feat)[2:].to(feat.device)
            # [bs, c, h_lvl, w_lvl] -> [bs, h_lvl*w_lvl, c]
            # feat = feat.view(batch_size, c, -1).permute(0, 2, 1)
            # pos_embed = pos_embed.view(batch_size, c, -1).permute(0, 2, 1)
            # lvl_pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)
            # [bs, h_lvl, w_lvl] -> [bs, h_lvl*w_lvl]
            if mask is not None:
                mask = mask.flatten(1)

            # feat_flatten.append(feat)
            # lvl_pos_embed_flatten.append(lvl_pos_embed)
            mask_flatten.append(mask)
            spatial_shapes.append(spatial_shape)

        # (bs, num_feat_points, dim)
        # feat_flatten = torch.cat(feat_flatten, 1)
        # lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        # (bs, num_feat_points), where num_feat_points = sum_lvl(h_lvl*w_lvl)
        if mask_flatten[0] is not None:
            mask_flatten = torch.cat(mask_flatten, 1)
        else:
            mask_flatten = None

        # (num_level, 2)
        spatial_shapes = torch.cat(spatial_shapes).view(-1, 2)
        level_start_index = torch.cat((
            spatial_shapes.new_zeros((1, )),  # (num_level)
            spatial_shapes.prod(1).cumsum(0)[:-1]))
        if mlvl_masks[0] is not None:
            valid_ratios = torch.stack(  # (bs, num_level, 2)
                [self.get_valid_ratio(m) for m in mlvl_masks], 1)
        else:
            valid_ratios = mlvl_feats[0].new_ones(batch_size, len(mlvl_feats),2)

        decoder_inputs_dict = dict(
            memory_mask=mask_flatten,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
        )
        return  decoder_inputs_dict


    def forward_encoder(self, 
                        feat: Tensor, 
                        feat_mask: Tensor,
                        feat_pos: Tensor, 
                        spatial_shapes: Tensor,
                        level_start_index: Tensor,
                        valid_ratios: Tensor , 
                        modality_keep : bool ) -> Dict:
        """Forward with Transformer encoder.

        The forward procedure of the transformer is defined as:
        'pre_transformer' -> 'encoder' -> 'pre_decoder' -> 'decoder'
        More details can be found at `TransformerDetector.forward_transformer`
        in `mmdet/detector/base_detr.py`.

        Args:
            feat (Tensor): Sequential features, has shape (bs, num_feat_points,
                dim).
            feat_mask (Tensor): ByteTensor, the padding mask of the features,
                has shape (bs, num_feat_points).
            feat_pos (Tensor): The positional embeddings of the features, has
                shape (bs, num_feat_points, dim).
            spatial_shapes (Tensor): Spatial shapes of features in all levels,
                has shape (num_levels, 2), last dimension represents (h, w).
            level_start_index (Tensor): The start index of each level.
                A tensor has shape (num_levels, ) and can be represented
                as [0, h_0*w_0, h_0*w_0+h_1*w_1, ...].
            valid_ratios (Tensor): The ratios of the valid width and the valid
                height relative to the width and the height of features in all
                levels, has shape (bs, num_levels, 2).

        Returns:
            dict: The dictionary of encoder outputs, which includes the
            `memory` of the encoder output.
        """
        memory  = self.encoder(
            query=feat,
            query_pos=feat_pos,
            key_padding_mask=feat_mask, 
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
        )
        if self.training : # 返回两个dict
            uni_encoder_outputs_dict = dict(
                memory=memory,  
                memory_mask=feat_mask,
                spatial_shapes=spatial_shapes,
            ) 
            fusion_memory = [torch.cat(torch.chunk(feat,2,dim=0),dim=1) for feat in memory]
            fusion_mask = feat_mask
            if feat_mask is not None :
                fusion_mask = [torch.cat(torch.chunk(mask,2,dim=0),dim=1) for mask in feat_mask]
            fusion_spatial_shapes = torch.cat([spatial_shapes,spatial_shapes],dim=0)
            aux_encoder_outputs_dict = dict(
                memory = fusion_memory , 
                memory_mask=fusion_mask,
                spatial_shapes=fusion_spatial_shapes,
            ) 
            return uni_encoder_outputs_dict , aux_encoder_outputs_dict , modality_keep
        else: # 测试 根据模态情况返回一个dict
            if modality_keep :
                fusion_memory = [torch.cat(torch.chunk(feat,2,dim=0),dim=1) for feat in memory]
                fusion_mask = feat_mask
                if feat_mask is not None :
                    fusion_mask = [torch.cat(torch.chunk(mask,2,dim=0),dim=1) for mask in feat_mask]
                fusion_spatial_shapes = torch.cat([spatial_shapes,spatial_shapes],dim=0)
                aux_encoder_outputs_dict = dict(
                    memory = fusion_memory , 
                    memory_mask=fusion_mask,
                    spatial_shapes=fusion_spatial_shapes,
                ) 
                return dict() , aux_encoder_outputs_dict , modality_keep
            else :
                uni_encoder_outputs_dict = dict(
                    memory=memory,  
                    memory_mask=feat_mask,
                    spatial_shapes=spatial_shapes,
                )  
        
                return uni_encoder_outputs_dict , dict() , modality_keep
    
   

    def pre_uni_decoder(
        self,
        memory: Tensor,
        memory_mask: Tensor,
        spatial_shapes: Tensor,
        batch_data_samples: OptSampleList = None,
    ) -> Tuple[Dict]:
        """Prepare intermediate variables before entering Transformer decoder.
        This version is modified for VIS+IR fusion where inputs are concatenated
        on the batch dimension.

        Args:
            memory (Tensor): The output embeddings of the Transformer encoder,
                has shape (2*bs, num_feat_points, dim).
            memory_mask (Tensor): The padding mask of the memory,
                has shape (2*bs, num_feat_points).
            spatial_shapes (Tensor): Spatial shapes of features in all levels.
                With shape (num_levels, 2).
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples, with length 2*bs. Defaults to None.

        Returns:
            tuple[dict]: The decoder_inputs_dict and head_inputs_dict.
        """
        bs, _, c = memory[-1].shape
        cls_out_features = self.bbox_head.cls_branches[
            self.decoder.num_layers].out_features

        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory[-1], memory_mask, spatial_shapes)
        enc_outputs_class = self.bbox_head.cls_branches[
            self.decoder.num_layers](
                output_memory)
        enc_outputs_coord_unact = self.bbox_head.reg_branches[
            self.decoder.num_layers](output_memory) + output_proposals

        # NOTE The DINO selects top-k proposals according to scores of
        # multi-class classification, while DeformDETR, where the input
        # is `enc_outputs_class[..., 0]` selects according to scores of
        # binary classification.
        topk_indices = torch.topk(
            enc_outputs_class.max(-1)[0], k=self.num_queries, dim=1)[1]
        topk_score = torch.gather(
            enc_outputs_class, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        topk_coords_unact = torch.gather(
            enc_outputs_coord_unact, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, 4))
        topk_coords = topk_coords_unact.sigmoid()
        topk_coords_unact = topk_coords_unact.detach()

        query = self.query_embedding.weight[:, None, :]
        query = query.repeat(1, bs, 1).transpose(0, 1)
        if self.training:
            dn_label_query, dn_bbox_query, dn_mask, dn_meta = \
                self.dn_query_generator(batch_data_samples * 2)  # 因为是两个模态 所以需要两份答案
            query = torch.cat([dn_label_query, query], dim=1)
            reference_points = torch.cat([dn_bbox_query, topk_coords_unact],
                                         dim=1)
        else:
            reference_points = topk_coords_unact
            dn_mask, dn_meta = None, None
        reference_points = reference_points.sigmoid()

        decoder_inputs_dict = dict(
            query=query,
            memory=memory,
            reference_points=reference_points,
            dn_mask=dn_mask)
        # NOTE DINO calculates encoder losses on scores and coordinates
        # of selected top-k encoder queries, while DeformDETR is of all
        # encoder queries.
        head_inputs_dict = dict(
            enc_outputs_class=topk_score,
            enc_outputs_coord=topk_coords,
            dn_meta=dn_meta) if self.training else dict()
        return decoder_inputs_dict, head_inputs_dict

    
    def pre_fusion_decoder(
        self,
        memory: Tensor,
        memory_mask: Tensor,
        spatial_shapes: Tensor,
        batch_data_samples: OptSampleList = None,
    ) -> Tuple[Dict]:
        """Prepare intermediate variables before entering Transformer decoder.
        This version is modified for VIS+IR fusion where inputs are concatenated
        on the batch dimension.

        Args:
            memory (Tensor): The output embeddings of the Transformer encoder,
                has shape (2*bs, num_feat_points, dim).
            memory_mask (Tensor): The padding mask of the memory,
                has shape (2*bs, num_feat_points).
            spatial_shapes (Tensor): Spatial shapes of features in all levels.
                With shape (num_levels, 2).
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples, with length 2*bs. Defaults to None.

        Returns:
            tuple[dict]: The decoder_inputs_dict and head_inputs_dict.
        """
        bs, _, c = memory[-1].shape
        
        if self.shared_head :
            cls_out_features = self.bbox_head.cls_branches[
            self.decoder.num_layers].out_features
        else :
            cls_out_features = self.fusion_bbox_head.cls_branches[
                self.decoder.num_layers].out_features

        output_memory, output_proposals = self.gen_aux_encoder_output_proposals(
            memory[-1], memory_mask, spatial_shapes)
        if self.shared_head:
            enc_outputs_class = self.bbox_head.cls_branches[
                self.decoder.num_layers](
                    output_memory)
            enc_outputs_coord_unact = self.bbox_head.reg_branches[
                self.decoder.num_layers](
                    output_memory) + output_proposals
        else :
            enc_outputs_class = self.fusion_bbox_head.cls_branches[
                self.decoder.num_layers](
                    output_memory)
            enc_outputs_coord_unact = self.fusion_bbox_head.reg_branches[
                self.decoder.num_layers](output_memory) + output_proposals

        # NOTE The DINO selects top-k proposals according to scores of
        # multi-class classification, while DeformDETR, where the input
        # is `enc_outputs_class[..., 0]` selects according to scores of
        # binary classification.
        topk_indices = torch.topk(
            enc_outputs_class.max(-1)[0], k=self.num_queries, dim=1)[1]
        topk_score = torch.gather(
            enc_outputs_class, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        topk_coords_unact = torch.gather(
            enc_outputs_coord_unact, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, 4))
        topk_coords = topk_coords_unact.sigmoid()
        topk_coords_unact = topk_coords_unact.detach()

        query = self.fusion_query_embedding.weight[:, None, :]
        query = query.repeat(1, bs, 1).transpose(0, 1)
        if self.training:
            dn_label_query, dn_bbox_query, dn_mask, dn_meta = \
                self.dn_query_generator(batch_data_samples)
            query = torch.cat([dn_label_query, query], dim=1)
            reference_points = torch.cat([dn_bbox_query, topk_coords_unact],
                                         dim=1)
        else:
            reference_points = topk_coords_unact
            dn_mask, dn_meta = None, None
        reference_points = reference_points.sigmoid()

        decoder_inputs_dict = dict(
            query=query,
            memory=memory,
            reference_points=reference_points,
            dn_mask=dn_mask)
        # NOTE DINO calculates encoder losses on scores and coordinates
        # of selected top-k encoder queries, while DeformDETR is of all
        # encoder queries.
        head_inputs_dict = dict(
            enc_outputs_class=topk_score,
            enc_outputs_coord=topk_coords,
            dn_meta=dn_meta) if self.training else dict()
        return decoder_inputs_dict, head_inputs_dict

    
    
    def forward_uni_decoder(self,
                        query: Tensor,
                        memory: Tensor,
                        memory_mask: Tensor,
                        reference_points: Tensor,
                        spatial_shapes: Tensor,
                        level_start_index: Tensor,
                        valid_ratios: Tensor,
                        dn_mask: Optional[Tensor] = None,
                        **kwargs) -> Dict:
        """Forward with Transformer decoder.

        The forward procedure of the transformer is defined as:
        'pre_transformer' -> 'encoder' -> 'pre_decoder' -> 'decoder'
        More details can be found at `TransformerDetector.forward_transformer`
        in `mmdet/detector/base_detr.py`.

        Args:
            query (Tensor): The queries of decoder inputs, has shape
                (bs, num_queries_total, dim), where `num_queries_total` is the
                sum of `num_denoising_queries` and `num_matching_queries` when
                `self.training` is `True`, else `num_matching_queries`.
            memory (Tensor): The output embeddings of the Transformer encoder,
                has shape (bs, num_feat_points, dim).
            memory_mask (Tensor): ByteTensor, the padding mask of the memory,
                has shape (bs, num_feat_points).
            reference_points (Tensor): The initial reference, has shape
                (bs, num_queries_total, 4) with the last dimension arranged as
                (cx, cy, w, h).
            spatial_shapes (Tensor): Spatial shapes of features in all levels,
                has shape (num_levels, 2), last dimension represents (h, w).
            level_start_index (Tensor): The start index of each level.
                A tensor has shape (num_levels, ) and can be represented
                as [0, h_0*w_0, h_0*w_0+h_1*w_1, ...].
            valid_ratios (Tensor): The ratios of the valid width and the valid
                height relative to the width and the height of features in all
                levels, has shape (bs, num_levels, 2).
            dn_mask (Tensor, optional): The attention mask to prevent
                information leakage from different denoising groups and
                matching parts, will be used as `self_attn_mask` of the
                `self.decoder`, has shape (num_queries_total,
                num_queries_total).
                It is `None` when `self.training` is `False`.

        Returns:
            dict: The dictionary of decoder outputs, which includes the
            `hidden_states` of the decoder output and `references` including
            the initial and intermediate reference_points.
        """
        inter_states, references = self.decoder(
            query=query,
            value=memory,
            key_padding_mask=memory_mask,
            self_attn_mask=dn_mask,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            reg_branches=self.bbox_head.reg_branches,
            **kwargs)

        if len(query) == self.num_queries:
            # NOTE: This is to make sure label_embeding can be involved to
            # produce loss even if there is no denoising query (no ground truth
            # target in this GPU), otherwise, this will raise runtime error in
            # distributed training.
            inter_states[0] += \
                self.dn_query_generator.label_embedding.weight[0, 0] * 0.0

        decoder_outputs_dict = dict(
            hidden_states=inter_states, references=list(references))
        return decoder_outputs_dict
    
    
    def forward_fusion_decoder(self,
                    query: Tensor,
                    memory: Tensor,
                    memory_mask: Tensor,
                    reference_points: Tensor,
                    spatial_shapes: Tensor,
                    level_start_index: Tensor,
                    valid_ratios: Tensor,
                    dn_mask: Optional[Tensor] = None,
                    **kwargs) -> Dict:
        """Forward with Transformer decoder.

        The forward procedure of the transformer is defined as:
        'pre_transformer' -> 'encoder' -> 'pre_decoder' -> 'decoder'
        More details can be found at `TransformerDetector.forward_transformer`
        in `mmdet/detector/base_detr.py`.

        Args:
            query (Tensor): The queries of decoder inputs, has shape
                (bs, num_queries_total, dim), where `num_queries_total` is the
                sum of `num_denoising_queries` and `num_matching_queries` when
                `self.training` is `True`, else `num_matching_queries`.
            memory (Tensor): The output embeddings of the Transformer encoder,
                has shape (bs, num_feat_points, dim).
            memory_mask (Tensor): ByteTensor, the padding mask of the memory,
                has shape (bs, num_feat_points).
            reference_points (Tensor): The initial reference, has shape
                (bs, num_queries_total, 4) with the last dimension arranged as
                (cx, cy, w, h).
            spatial_shapes (Tensor): Spatial shapes of features in all levels,
                has shape (num_levels, 2), last dimension represents (h, w).
            level_start_index (Tensor): The start index of each level.
                A tensor has shape (num_levels, ) and can be represented
                as [0, h_0*w_0, h_0*w_0+h_1*w_1, ...].
            valid_ratios (Tensor): The ratios of the valid width and the valid
                height relative to the width and the height of features in all
                levels, has shape (bs, num_levels, 2).
            dn_mask (Tensor, optional): The attention mask to prevent
                information leakage from different denoising groups and
                matching parts, will be used as `self_attn_mask` of the
                `self.decoder`, has shape (num_queries_total,
                num_queries_total).
                It is `None` when `self.training` is `False`.

        Returns:
            dict: The dictionary of decoder outputs, which includes the
            `hidden_states` of the decoder output and `references` including
            the initial and intermediate reference_points.
        """
        inter_states, references = self.fusion_decoder(
            query=query,  
            value=memory, # 传入的是list decoder可以自适应处理
            key_padding_mask=memory_mask,
            self_attn_mask=dn_mask,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            reg_branches=self.bbox_head.reg_branches,
            **kwargs)

        if len(query) == self.num_queries:
            # NOTE: This is to make sure label_embeding can be involved to
            # produce loss even if there is no denoising query (no ground truth
            # target in this GPU), otherwise, this will raise runtime error in
            # distributed training.
            inter_states[0] += \
                self.dn_query_generator.label_embedding.weight[0, 0] * 0.0

        decoder_outputs_dict = dict(
            hidden_states=inter_states, references=list(references))
        return decoder_outputs_dict
    



    def gen_encoder_output_proposals(
            self, memory: Tensor, memory_mask: Tensor,
            spatial_shapes: Tensor) -> Tuple[Tensor, Tensor]:
        """Generate proposals from encoded memory. The function will only be
        used when `as_two_stage` is `True`.

        Args:
            memory (Tensor): The output embeddings of the Transformer encoder,
                has shape (bs, num_feat_points, dim).
            memory_mask (Tensor): ByteTensor, the padding mask of the memory,
                has shape (bs, num_feat_points).
            spatial_shapes (Tensor): Spatial shapes of features in all levels,
                has shape (num_levels, 2), last dimension represents (h, w).

        Returns:
            tuple: A tuple of transformed memory and proposals.

            - output_memory (Tensor): The transformed memory for obtaining
              top-k proposals, has shape (bs, num_feat_points, dim).
            - output_proposals (Tensor): The inverse-normalized proposal, has
              shape (batch_size, num_keys, 4) with the last dimension arranged
              as (cx, cy, w, h).
        """

        bs = memory.size(0)
        proposals = []
        _cur = 0  # start index in the sequence of the current level
        for lvl, HW in enumerate(spatial_shapes):
            H, W = HW

            if memory_mask is not None:
                mask_flatten_ = memory_mask[:, _cur:(_cur + H * W)].view(
                    bs, H, W, 1)
                valid_H = torch.sum(~mask_flatten_[:, :, 0, 0],
                                    1).unsqueeze(-1)
                valid_W = torch.sum(~mask_flatten_[:, 0, :, 0],
                                    1).unsqueeze(-1)
                scale = torch.cat([valid_W, valid_H], 1).view(bs, 1, 1, 2)
            else:
                if not isinstance(HW, torch.Tensor):
                    HW = memory.new_tensor(HW)
                scale = HW.unsqueeze(0).flip(dims=[0, 1]).view(1, 1, 1, 2)
            grid_y, grid_x = torch.meshgrid(
                torch.linspace(
                    0, H - 1, H, dtype=torch.float32, device=memory.device),
                torch.linspace(
                    0, W - 1, W, dtype=torch.float32, device=memory.device))
            grid = torch.cat([grid_x.unsqueeze(-1), grid_y.unsqueeze(-1)], -1)
            grid = (grid.unsqueeze(0).expand(bs, -1, -1, -1) + 0.5) / scale
            wh = torch.ones_like(grid) * 0.05 * (2.0**lvl)
            proposal = torch.cat((grid, wh), -1).view(bs, -1, 4)
            proposals.append(proposal)
            _cur += (H * W)
        output_proposals = torch.cat(proposals, 1)
        # do not use `all` to make it exportable to onnx
        output_proposals_valid = (
            (output_proposals > 0.01) & (output_proposals < 0.99)).sum(
                -1, keepdim=True) == output_proposals.shape[-1]
        

        # inverse_sigmoid
        output_proposals = torch.log(output_proposals / (1 - output_proposals))
        if memory_mask is not None:
            output_proposals = output_proposals.masked_fill(
                memory_mask.unsqueeze(-1), float('inf'))
        output_proposals = output_proposals.masked_fill(
            ~output_proposals_valid, float('inf'))

        output_memory = memory
        if memory_mask is not None:
            output_memory = output_memory.masked_fill(
                memory_mask.unsqueeze(-1), float(0))
        output_memory = output_memory.masked_fill(~output_proposals_valid,
                                                  float(0))
        output_memory = self.memory_trans_fc(output_memory)
        output_memory = self.memory_trans_norm(output_memory)
        # [bs, sum(hw), 2]
        return output_memory, output_proposals
    
    def gen_aux_encoder_output_proposals(
            self, memory: Tensor, memory_mask: Tensor,
            spatial_shapes: Tensor) -> Tuple[Tensor, Tensor]:
        """Generate proposals from encoded memory. The function will only be
        used when `as_two_stage` is `True`.

        Args:
            memory (Tensor): The output embeddings of the Transformer encoder,
                has shape (bs, num_feat_points, dim).
            memory_mask (Tensor): ByteTensor, the padding mask of the memory,
                has shape (bs, num_feat_points).
            spatial_shapes (Tensor): Spatial shapes of features in all levels,
                has shape (num_levels, 2), last dimension represents (h, w).

        Returns:
            tuple: A tuple of transformed memory and proposals.

            - output_memory (Tensor): The transformed memory for obtaining
              top-k proposals, has shape (bs, num_feat_points, dim).
            - output_proposals (Tensor): The inverse-normalized proposal, has
              shape (batch_size, num_keys, 4) with the last dimension arranged
              as (cx, cy, w, h).
        """

        bs = memory.size(0)
        proposals = []
        _cur = 0  # start index in the sequence of the current level
        for lvl, HW in enumerate(spatial_shapes):
            H, W = HW

            if memory_mask is not None:
                mask_flatten_ = memory_mask[:, _cur:(_cur + H * W)].view(
                    bs, H, W, 1)
                valid_H = torch.sum(~mask_flatten_[:, :, 0, 0],
                                    1).unsqueeze(-1)
                valid_W = torch.sum(~mask_flatten_[:, 0, :, 0],
                                    1).unsqueeze(-1)
                scale = torch.cat([valid_W, valid_H], 1).view(bs, 1, 1, 2)
            else:
                if not isinstance(HW, torch.Tensor):
                    HW = memory.new_tensor(HW)
                scale = HW.unsqueeze(0).flip(dims=[0, 1]).view(1, 1, 1, 2)
            grid_y, grid_x = torch.meshgrid(
                torch.linspace(
                    0, H - 1, H, dtype=torch.float32, device=memory.device),
                torch.linspace(
                    0, W - 1, W, dtype=torch.float32, device=memory.device))
            grid = torch.cat([grid_x.unsqueeze(-1), grid_y.unsqueeze(-1)], -1)
            grid = (grid.unsqueeze(0).expand(bs, -1, -1, -1) + 0.5) / scale
            wh = torch.ones_like(grid) * 0.05 * (2.0**lvl)
            proposal = torch.cat((grid, wh), -1).view(bs, -1, 4)
            proposals.append(proposal)
            _cur += (H * W)
        output_proposals = torch.cat(proposals, 1)
        # do not use `all` to make it exportable to onnx
        output_proposals_valid = (
            (output_proposals > 0.01) & (output_proposals < 0.99)).sum(
                -1, keepdim=True) == output_proposals.shape[-1]
        
        
        # inverse_sigmoid
        output_proposals = torch.log(output_proposals / (1 - output_proposals))
        if memory_mask is not None:
            output_proposals = output_proposals.masked_fill(
                memory_mask.unsqueeze(-1), float('inf'))
        output_proposals = output_proposals.masked_fill(
            ~output_proposals_valid, float('inf'))

        output_memory = memory
        if memory_mask is not None:
            output_memory = output_memory.masked_fill(
                memory_mask.unsqueeze(-1), float(0))
        output_memory = output_memory.masked_fill(~output_proposals_valid,
                                                  float(0))
        output_memory = self.fusion_memory_trans_fc(output_memory)
        output_memory = self.fusion_memory_trans_norm(output_memory)
        # [bs, sum(hw), 2]
        return output_memory, output_proposals