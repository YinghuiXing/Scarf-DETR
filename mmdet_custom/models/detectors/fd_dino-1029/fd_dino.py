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
from .rgbt_dino_layers import (RGBT_DinoTransformerDecoder ,
                            SlideWindowEncoder)
from mmdet.models.layers import (
                      DeformableDetrTransformerEncoder,
                       SinePositionalEncoding)

@MODELS.register_module()
class FD_DINO(DINO):
    
    def __init__(self, *args,**kwargs) -> None:  
        super().__init__(*args, **kwargs)
        
    
    def _init_layers(self) -> None:
        self.positional_encoding = SinePositionalEncoding(
            **self.positional_encoding)
        
        # aux encoder 暂时直接利用encoder配置进行构建
        self.aux_encoder = copy.deepcopy(self.encoder)
        self.aux_encoder['num_layers'] = 3  
        self.aux_encoder.pop('num_cp')  # 硬性不使用cp
        self.aux_encoder = SlideWindowEncoder(**self.aux_encoder)

        # 
        self.decoder = RGBT_DinoTransformerDecoder(**self.decoder)  # 集成了单模检测和融合检测的逻辑
        self.encoder = DeformableDetrTransformerEncoder(**self.encoder)
        
        self.embed_dims = self.encoder.embed_dims
        self.query_embedding = nn.Embedding(self.num_queries, self.embed_dims)
        
        # -----------  recover 
        self.fusion_query_embedding = nn.Embedding(self.num_queries, self.embed_dims)
        # fusion head 
        self.N = 2 
        self.fusion_bbox_head = copy.deepcopy(self.bbox_head)  # 融合检测头结构和单模检测结构一致
        self.fusion_bbox_head.reg_branches = self.fusion_bbox_head.reg_branches[self.N-1:] # 减少前两个回归分支
        self.fusion_bbox_head.cls_branches = self.fusion_bbox_head.cls_branches[self.N-1:] # 减少前两个分类分支
        # self.fusion_bbox_head.reg_branches = self.fusion_bbox_head.reg_branches[self.N:] # 减少前两个回归分支
        # self.fusion_bbox_head.cls_branches = self.fusion_bbox_head.cls_branches[self.N:] # 减少前两个分类分支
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
        self.aux_level_embed = nn.Parameter(
            torch.Tensor(self.num_feature_levels, self.embed_dims))
        self.fusion_memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.fusion_memory_trans_norm = nn.LayerNorm(self.embed_dims)


     # ----------------  loss   -------------
    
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
        

        # 训练期间 不可能是单模态 fusion inputs dict 恒不为 None 
        head_inputs_dict , fusion_inputs_dict = self.forward_transformer(img_feats,
                                                       batch_data_samples)


        # check 
        # for k , v in head_inputs_dict.items() :
        #     if isinstance(v,Tensor) :
        #         print(f"{k} : {v.shape}")
        # exit()
        losses = self.bbox_head.loss(
            **head_inputs_dict, batch_data_samples=batch_data_samples * 2)  # 计算单模的loss
        fusion_losses = self.fusion_bbox_head.loss(
            **fusion_inputs_dict, batch_data_samples=batch_data_samples)  # 计算双模的loss

        # # 合并
        fusion_losses = {f"fusion_{k}": v for k, v in fusion_losses.items()}
        losses.update(fusion_losses)
        return losses
    
    # ----------------  loss   -------------
    # ----------------  predict -------------
    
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

        # 单模下 fusion inputs dict is None 
        # head_inputs_dict , fusion_inputs_dict = self.forward_transformer(img_feats,
        #                                             batch_data_samples)

        if len(img_feats) == 2 : # 双模  使用融合检测头
            _ , fusion_inputs_dict = self.forward_transformer(img_feats,
                                                    batch_data_samples)
            results_list = self.fusion_bbox_head.predict(
                **fusion_inputs_dict,
                rescale=rescale,
                batch_data_samples=batch_data_samples)
            batch_data_samples = self.add_pred_to_datasample(
                batch_data_samples, results_list) 
        else :  # 单模下 使用单模检测头
            head_inputs_dict , _ = self.forward_transformer(img_feats,
                                                    batch_data_samples)
            results_list = self.bbox_head.predict(
                **head_inputs_dict,
                rescale=rescale,
                batch_data_samples=batch_data_samples)
            batch_data_samples = self.add_pred_to_datasample(
                batch_data_samples, results_list)
        return batch_data_samples

 
    # ---------------- predict -------------
    
    # 微小的改动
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
        aux_lvl_pos_embed_flatten = []  # 为融合设计的pos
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
            aux_lvl_pos_embed = pos_embed + self.aux_level_embed[lvl].view(1, 1, -1)
            # [bs, h_lvl, w_lvl] -> [bs, h_lvl*w_lvl]
            if mask is not None:
                mask = mask.flatten(1)

            feat_flatten.append(feat)
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            aux_lvl_pos_embed_flatten.append(aux_lvl_pos_embed)  # for fusion 
            mask_flatten.append(mask)
            spatial_shapes.append(spatial_shape)

        # (bs, num_feat_points, dim)
        feat_flatten = torch.cat(feat_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        aux_lvl_pos_embed_flatten = torch.cat(aux_lvl_pos_embed_flatten, 1)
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

        
        # prepare for fusion  
        if keep: 
            fusion_spatial_shapes = torch.cat([spatial_shapes,spatial_shapes],dim=0) # torch.Size([8,2]) 
            fusion_level_start_index = torch.cat((
                fusion_spatial_shapes.new_zeros((1, )),  # (num_level)
                fusion_spatial_shapes.prod(1).cumsum(0)[:-1])) # torch.Size([8]) 
            fusion_valid_ratios = mlvl_feats[0].new_ones(batch_size // 2, len(mlvl_feats) * 2 ,2) # torch.Size([1,8,2]) 
        else :
            fusion_spatial_shapes = None 
            fusion_level_start_index = None 
            fusion_valid_ratios = None
        
        # 准备返回
        encoder_inputs_dict = dict(
            feat=feat_flatten,
            feat_mask=mask_flatten,
            feat_pos=lvl_pos_embed_flatten,
            aux_feat_pos = aux_lvl_pos_embed_flatten ,  # for memory enhance
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            modality_keep = keep)
        decoder_inputs_dict = dict(
            memory_mask=mask_flatten,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            # 馈送给融合分支的信息  包含8尺度信息
            fusion_spatial_shapes=fusion_spatial_shapes,
            fusion_level_start_index=fusion_level_start_index,
            fusion_valid_ratios=fusion_valid_ratios,)
        return encoder_inputs_dict, decoder_inputs_dict
    
 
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
        encoder_inputs_dict, decoder_inputs_dict = self.pre_transformer( 
            img_feats, batch_data_samples)

        encoder_outputs_dict = self.forward_encoder(**encoder_inputs_dict) 
        

        tmp_dec_in, head_inputs_dict , fusion_head_inputs_dict = self.pre_decoder(
            **encoder_outputs_dict, batch_data_samples=batch_data_samples)


        decoder_inputs_dict.update(tmp_dec_in)


        decoder_outputs_dict , fusion_decoder_outputs_dict = self.forward_decoder(**decoder_inputs_dict)

        
        head_inputs_dict.update(decoder_outputs_dict)
        
    
        fusion_head_inputs_dict.update(fusion_decoder_outputs_dict)
        
        return head_inputs_dict , fusion_head_inputs_dict



    def forward_encoder(self, feat: Tensor, 
                        feat_mask: Tensor,
                        feat_pos: Tensor, 
                        aux_feat_pos : Tensor ,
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
        enhance_memory = None
        # if modality_keep : 
        #     bs , qlen , dim = memory.shape
        #     enhance_memory = memory.view(bs//2,qlen * 2 , dim) 
        if modality_keep :
            enhance_memory = self.aux_encoder(
                query=memory.detach(),  # 阻断梯度 融合分支基于共享encoder继续加工 但是不影响单模态分支
                # query = memory , 
                query_pos=aux_feat_pos,  # 不解除梯度
                key_padding_mask=feat_mask, 
                spatial_shapes=spatial_shapes, # [4,2]
                level_start_index=level_start_index, # [4,]
                valid_ratios=valid_ratios, # [2bs, 4 , 2]
            )
        encoder_outputs_dict = dict(
            memory=memory,
            enhance_memory = enhance_memory ,
            memory_mask=feat_mask,
            spatial_shapes=spatial_shapes,
            modality_keep=modality_keep)
        return encoder_outputs_dict
    
   

    def pre_decoder(
        self,
        memory: Tensor,
        enhance_memory : Tensor ,
        memory_mask: Tensor,
        spatial_shapes: Tensor,
        modality_keep : bool ,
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
        
        if modality_keep :  # fusion 初始化 query
            
            # 基于enhance_memory生成fusion的query和reference points
            bs , q_len , c = enhance_memory.shape 
            cls_out_features = self.fusion_bbox_head.cls_branches[
                -1].out_features  # 检测任务的类别个数

            fusion_output_memory, fusion_output_proposals = self.fusion_gen_encoder_output_proposals(
                enhance_memory.view(bs*2,q_len//2,c), # 与torch.cat(torch.chunk(enhance_memory,2,dim=1),dim=0)等价  但是view有零拷贝优势
                memory_mask, 
                spatial_shapes)

            # Get class and box predictions for all proposals from both modalities
            fusion_enc_outputs_class = self.fusion_bbox_head.cls_branches[    # 分类预测
                -1](
                    fusion_output_memory)
                
            fusion_enc_outputs_coord_unact = self.fusion_bbox_head.reg_branches[  # 坐标预测
                -1](
                    fusion_output_memory) + fusion_output_proposals
            
            # --- Fusion Logic Starts Here ---
            # Split the 2*bs results into visual and infrared streams
            enc_outputs_class_vis, enc_outputs_class_ir = torch.chunk(
                fusion_enc_outputs_class, 2, dim=0)
            enc_outputs_coord_unact_vis, enc_outputs_coord_unact_ir = torch.chunk(
                fusion_enc_outputs_coord_unact, 2, dim=0)
            
            # Fuse the scores by taking the maximum confidence score for any class at each proposal location.
            # This ensures that a proposal is selected if it's strong in *either* modality.
            # Shape of scores_vis/ir: (bs, num_proposals)
            scores_vis = enc_outputs_class_vis.max(-1)[0]  # 每个提案中最高置信分数
            scores_ir = enc_outputs_class_ir.max(-1)[0]  # 每个提案中最高置信分数
            fused_scores = torch.max(scores_vis, scores_ir)  # (bs,N) 对两个模态的最高置信分数逐元素取最大值    对于每一个提案的位置选取最高的置信度作为融合分数

            # Select top-k proposals based on the fused scores. This gives one set of indices per pair.
            # Shape of topk_indices: (bs, num_queries)
            topk_indices = torch.topk(fused_scores, k= self.num_queries, dim=1)[1] 

            # Now, gather the corresponding class logits and coordinates.
            # We will pick the data from the modality that had the higher score for that chosen proposal.
            
            # Gather the max scores for only the top-k proposals to create a selection mask
            topk_scores_vis_specific = torch.gather(scores_vis, 1, topk_indices) # (bs,k)
            topk_scores_ir_specific = torch.gather(scores_ir, 1, topk_indices) # (bs,k)
            
            # Create a mask: True where IR score is greater, False where VIS score is greater or equal
            # Shape: (bs, num_queries, 1) to allow broadcasting
            ir_is_better_mask = (topk_scores_ir_specific > topk_scores_vis_specific).unsqueeze(-1)

            # Helper for gathering: expand topk_indices for feature dimensions
            topk_indices_broadcast = topk_indices.unsqueeze(-1)
            
            # Gather top-k class logits from both modalities
            topk_class_vis = enc_outputs_class_vis.gather(
                                1, 
                                topk_indices.unsqueeze(-1).expand(-1, -1, cls_out_features)) # （bs,k,c)
            topk_class_ir = enc_outputs_class_ir.gather(
                                1, 
                                topk_indices.unsqueeze(-1).expand(-1, -1, cls_out_features)) # （bs,k,c)
            
            # Gather top-k coordinates from both modalities
            topk_coords_unact_vis = enc_outputs_coord_unact_vis.gather(
                                1,
                                topk_indices.unsqueeze(-1).expand(-1, -1, 4))  # （bs,k,4)
            topk_coords_unact_ir = enc_outputs_coord_unact_ir.gather(
                                1, 
                                topk_indices_broadcast.repeat(1, 1, 4))  # （bs,k,4)
            
            # Use the mask to select the final class logits and coordinates
            fusion_topk_score = torch.where(ir_is_better_mask, topk_class_ir, topk_class_vis)   #  
            fusion_topk_coords_unact = torch.where(ir_is_better_mask, topk_coords_unact_ir, topk_coords_unact_vis)

            # --- Fusion Logic Ends Here ---
            fusion_topk_coords = fusion_topk_coords_unact.sigmoid()  # 参与 head input dict
            fusion_topk_coords_unact = fusion_topk_coords_unact.detach()  # fusion的reference points  留到decoder中再去detach
        # ---------------------------------------------------------
        
        
        # -------- 单模态处理 ----------
        bs, _, c = memory.shape
        cls_out_features = self.bbox_head.cls_branches[
            self.decoder.num_layers].out_features

        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, 
            memory_mask, 
            spatial_shapes)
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
        topk_coords = topk_coords_unact.sigmoid()  # sigmoid激活压缩后馈送给检测头
        topk_coords_unact = topk_coords_unact.detach() # 参考点  留到decoder中再去detach

        # ---------------- 单模态处理完毕 -----------------------------------------
        query = self.query_embedding.weight[:, None, :]
        query = query.repeat(1, bs, 1).transpose(0, 1)
        
        if modality_keep :  # 双模下

            fusion_query = self.fusion_query_embedding.weight[:,None,:] 
            fusion_query = fusion_query.repeat(1, bs // 2 , 1).transpose(0, 1)

            if self.training:  # 双模 && 训练
                dn_label_query, dn_bbox_query, dn_mask, dn_meta = \
                    self.dn_query_generator(batch_data_samples * 2)  # 临时翻倍
                query = torch.cat([dn_label_query,  query], dim=1)
                reference_points = torch.cat([dn_bbox_query, topk_coords_unact],dim=1)
                
                # # dn_bbox_query (bs, num_denoising_queries, 4) with the last dimension arranged as (cx, cy, w, h).
                # # ---------- fusion query & fusion_reference_points
                fusion_dn_label_query, fusion_dn_bbox_query, fusion_dn_mask, fusion_dn_meta = \
                    self.dn_query_generator(batch_data_samples)  
                fusion_query = torch.cat([fusion_dn_label_query, fusion_query], dim=1)
                fusion_reference_points = torch.cat([fusion_dn_bbox_query, fusion_topk_coords_unact], dim=1)
                # print(dn_label_query.shape , fusion_dn_label_query.shape , dn_bbox_query.shape , fusion_dn_bbox_query.shape, dn_mask.shape, fusion_dn_mask.shape , dn_meta , fusion_dn_meta) 
                # exit()
                # ----------- fusion
            else:  # 双模 && 推理
                reference_points = topk_coords_unact  # 没有dn
                dn_mask, dn_meta = None, None
                fusion_reference_points = fusion_topk_coords_unact  # 没有dn
                fusion_dn_mask , fusion_dn_meta = None , None
       
            reference_points = reference_points.sigmoid()  #  参考点范围压缩(0,1) 注意已经detach了
            fusion_reference_points = fusion_reference_points.sigmoid()  # 参考点范围压缩(0,1)  必不可少  否则网络不稳定直接导致匈牙利爆掉
            
            # recover
            decoder_inputs_dict = dict(
                # 单模解码
                query = query,
                memory = memory,
                reference_points=reference_points,  # 已经detach且压缩
                dn_mask=dn_mask,
                # 关于融合的信息
                modality_keep = modality_keep , 
                fusion_query = fusion_query , 
                enhance_memory = enhance_memory , 
                fusion_reference_points = fusion_reference_points,  # 已经detach且压缩
                fusion_dn_mask = fusion_dn_mask,
            )
            
            # NOTE DINO calculates encoder losses on scores and coordinates
            # of selected top-k encoder queries, while DeformDETR is of all
            # encoder queries.
            head_inputs_dict = dict(
                enc_outputs_class=topk_score,
                enc_outputs_coord=topk_coords,
                dn_meta=dn_meta) if self.training else dict()
            
            fusion_head_inputs_dict = dict (
                enc_outputs_class=fusion_topk_score,
                enc_outputs_coord=fusion_topk_coords,
                dn_meta = fusion_dn_meta) if self.training else dict()  # training时候 fusion_head_inputs_d
            return decoder_inputs_dict, head_inputs_dict , fusion_head_inputs_dict  # decoder_inputs_dict


        else :  # 单模态 && 推理  
            reference_points = topk_coords_unact.sigmoid() # detach后再压缩作为参考点
            dn_mask, dn_meta = None, None
            decoder_inputs_dict = dict(
                query=query,
                memory=memory,
                reference_points=reference_points,
                dn_mask=dn_mask,
                # 单模态下没有融合相关的信息
                enhance_memory = None ,  # 单模态下 融合分支不工作
                modality_keep = False , 
            )
            # NOTE DINO calculates encoder losses on scores and coordinates
            # of selected top-k encoder queries, while DeformDETR is of all
            # encoder queries.
            head_inputs_dict = dict(
                enc_outputs_class=topk_score,
                enc_outputs_coord=topk_coords,
                dn_meta=dn_meta) if self.training else dict()
            
            fusion_head_inputs_dict = dict()
            return decoder_inputs_dict, head_inputs_dict , fusion_head_inputs_dict

            
    
    # forward  decoder保持不动
    def forward_decoder(self,
                        query: Tensor,
                        memory: Tensor,
                        memory_mask: Tensor,
                        reference_points: Tensor,
                        spatial_shapes: Tensor,
                        level_start_index: Tensor,
                        valid_ratios: Tensor,
                        dn_mask: Optional[Tensor] = None,
                        # 关于融合信息
                        modality_keep : bool = True , 
                        enhance_memory : Tensor = None , 
                        fusion_query : Tensor = None ,
                        fusion_spatial_shapes : Tensor = None ,
                        fusion_level_start_index : Tensor = None ,
                        fusion_valid_ratios : Tensor = None ,
                        fusion_reference_points : Tensor = None,
                        fusion_dn_mask : Tensor = None ,
                        # 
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
        dn_mask_only = None 
        if self.training and modality_keep:
            num_dn_queries = fusion_query.shape[1] - self.num_queries 
            dn_mask_only = fusion_dn_mask[:num_dn_queries,:num_dn_queries]
        inter_states, references , fusion_inter_states , fusion_references = self.decoder(
            query=query,
            value=memory,
            key_padding_mask=memory_mask,
            self_attn_mask=dn_mask,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            reg_branches=self.bbox_head.reg_branches,
            # 有关融合 
            enhance_value = enhance_memory ,
            modality_keep = modality_keep , 
            fusion_query = fusion_query ,
            fusion_spatial_shapes = fusion_spatial_shapes,
            fusion_level_start_index = fusion_level_start_index , 
            fusion_valid_ratios  = fusion_valid_ratios , 
            fusion_reference_points = fusion_reference_points , 
            fusion_reg_branches = self.fusion_bbox_head.reg_branches ,
            fusion_dn_mask = fusion_dn_mask,
            dn_mask_only = dn_mask_only , 
            **kwargs)

        if len(query) == self.num_queries:
            # NOTE: This is to make sure label_embeding can be involved to
            # produce loss even if there is no denoising query (no ground truth
            # target in this GPU), otherwise, this will raise runtime error in
            # distributed training.
            inter_states[0] += \
                self.dn_query_generator.label_embedding.weight[0, 0] * 0.0
    
        decoder_outputs_dict = dict(hidden_states=inter_states, references=list(references))
        

        fusion_outputs_dict =  dict(
                hidden_states=fusion_inter_states, 
                references=list(fusion_references)) if modality_keep else dict()
        
        # len(inter_states) : 6 
        # len(list(references)) : 7
        # len(fusion_inter_states) : 4
        # len(list(fusion_references)) : 5
        
        return decoder_outputs_dict , fusion_outputs_dict 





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
        
        # -----------------  FIX: ADD CLAMP HERE  -----------------
        # 在 log 之前 clamp，防止 log(负数) 导致 NaN
        eps = 1e-8
        output_proposals = output_proposals.clamp(min=eps, max=1 - eps)
        # ---------------------------------------------------------    
        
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
    
    def fusion_gen_encoder_output_proposals(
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
        
        # -----------------  FIX: ADD CLAMP HERE  -----------------
        # 在 log 之前 clamp，防止 log(负数) 导致 NaN
        eps = 1e-8
        output_proposals = output_proposals.clamp(min=eps, max=1 - eps)
        # ---------------------------------------------------------    
        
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