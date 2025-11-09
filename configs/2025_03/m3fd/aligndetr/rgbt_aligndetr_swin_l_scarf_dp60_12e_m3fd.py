
import sys
sys.path.append('/data/yangshuo/work')

custom_imports = dict(
    imports=['mmdet_custom.datasets.transforms.transforms',
             'mmdet_custom.datasets.transforms.merge',
             'mmdet_custom.datasets.transforms.data_preprocessor',
             'mmdet_custom.models.detectors.align_detr'], allow_failed_imports=False)

randomness = dict(seed=2024)

_base_ = [
    '../../model_cfg/aligndetr.py',
    # '../dataset/m3fd_pseudodp60_ssj.py',
    #  '../dataset/m3fd_pseudodp60_detr.py',
    '../dataset/m3fd_inf_detr.py',
    '../../schedule_cfg/schedule.py', 
    '../../optimizer_cfg/adamw_dev.py',
    'mmdet::_base_/default_runtime.py'
]
num_levels = 5
num_classes = 6
pretrained = '/data/yangshuo/work/pretrained/swin_large_patch4_window12_384_22k.pth'  # noqa
load_from = '/data/yangshuo/work/pretrained/dino-5scale_swin-l_8xb2-36e_coco-5486e051.pth'
model = dict(
    type='DINO',
    num_queries=900,  # num_matching_queries
    num_feature_levels=num_levels,
    with_box_refine=True,
    as_two_stage=True,
    data_preprocessor=dict(
        type='RGBT_DetDataPreprocessor',
        mean=[127.05,123.35,116.98,127.05,123.35,116.98,] , 
        std=[56.05,55.41,55.54,56.05,55.41,55.54,],
        bgr_to_rgb=True,
        pad_size_divisor=1),
    backbone=dict(
        _delete_=True,
        type='RGBT_SwinTransformer',
        pretrain_img_size=384,
        embed_dims=192,
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
        window_size=12,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.2,
        patch_norm=True,
        out_indices=(0, 1, 2, 3),
        # Please only add indices that would be used
        # in FPN, otherwise some parameter will not be used
        with_cp=True,
        convert_weights=True,
        init_cfg=dict(type='Pretrained', checkpoint=pretrained)
    ),
    neck=dict(
        _delete_ = True ,
        type = "RGBT_Scarf" ,
        in_channels=[192, 384, 768, 1536],
        num_heads=[6, 12, 24, 48],
        out_channels = 256 ,   
        num_fusion = [2,2,2,2] , 
        num_cp = [2,2,2,2] , # 每个尺度的前两层使用cp  
        # num_cp = [0,0,0,0] , # 每个尺度的前两层使用cp  
        out_scales = num_levels , 
        pretrained=dict(type='Pretrained', checkpoint=load_from),
    ),
    encoder=dict(
        num_layers=6,
        num_cp = 6 , 
        layer_cfg=dict(
            self_attn_cfg=dict(embed_dims=256, num_levels=num_levels,
                               dropout=0.0),  # 0.1 for DeformDETR
            ffn_cfg=dict(
                embed_dims=256,
                feedforward_channels=2048,  # 1024 for DeformDETR
                ffn_drop=0.0))),  # 0.1 for DeformDETR
    decoder=dict(
        num_layers=6,
        return_intermediate=True,
        layer_cfg=dict(
            self_attn_cfg=dict(embed_dims=256, num_heads=8,
                               dropout=0.0),  # 0.1 for DeformDETR
            cross_attn_cfg=dict(embed_dims=256, num_levels=num_levels,
                                dropout=0.0),  # 0.1 for DeformDETR
            ffn_cfg=dict(
                embed_dims=256,
                feedforward_channels=2048,  # 1024 for DeformDETR
                ffn_drop=0.0)),  # 0.1 for DeformDETR
        post_norm_cfg=None),
    positional_encoding=dict(
        num_feats=128,
        normalize=True,
        # AlignDETR: Set offset and temperature the same as DeformDETR.
        offset=-0.5,  # -0.5 for DeformDETR
        temperature=10000),  # 10000 for DeformDETR
    bbox_head=dict(
        type='AlignDETRHead',
        # AlignDETR: First 6 elements of `all_layers_num_gt_repeat` are for
        #   decoder layers' outputs. The last element is for encoder layer.
        all_layers_num_gt_repeat=[2, 2, 2, 2, 2, 1, 2],
        alpha=0.25,
        gamma=2.0,
        tau=1.5,
        num_classes=num_classes,
        sync_cls_avg_factor=True,
        loss_cls=dict(
            type='CrossEntropyLoss', use_sigmoid=True,
            loss_weight=1.0),  # 2.0 in DeformDETR
        loss_bbox=dict(type='L1Loss', loss_weight=5.0),
        loss_iou=dict(type='GIoULoss', loss_weight=2.0)),
    dn_cfg=dict(  # TODO: Move to model.train_cfg ?
        label_noise_scale=0.5,
        box_noise_scale=1.0,  # 0.4 for DN-DETR
        group_cfg=dict(dynamic=True, num_groups=None,
                       num_dn_queries=100)),  # TODO: half num_dn_queries
    # training and testing settings
    train_cfg=dict(
        assigner=dict(
            type='MixedHungarianAssigner',
            match_costs=[
                dict(type='FocalLossCost', weight=2.0),
                dict(type='BBoxL1Cost', weight=5.0, box_format='xywh'),
                dict(type='IoUCost', iou_mode='giou', weight=2.0)
            ])),
    test_cfg=dict(max_per_img=300))  # 100 for DeformDETR


train_dataloader = dict(
    batch_size=1,
)

visualizer=dict(type='Visualizer', vis_backends=[dict(type='TensorboardVisBackend')])

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        max_keep_ckpts=1))
