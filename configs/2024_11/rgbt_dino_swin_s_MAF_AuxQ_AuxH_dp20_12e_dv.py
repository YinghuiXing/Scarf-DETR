'''
    双光DINO(一个swin-small独立的backbone)
    双光的配置文件
    backbone : swin
'''
import sys
sys.path.append('/data/yangshuo/work')

custom_imports = dict(
    imports=['mmdet_custom.datasets.gaiic_coco',
             'mmdet_custom.datasets.transforms.transforms',
             'mmdet_custom.datasets.transforms.merge',
             'mmdet_custom.datasets.transforms.data_preprocessor',
             'mmdet_custom.models.backbones',
             'mmdet_custom.models.necks',
             'mmdet_custom.models.layers',
             'mmdet_custom.models.dense_heads',],
    allow_failed_imports=False)

randomness = dict(seed=2024)

_base_ = [
    'model_cfg/makima_dino_auxq_auxh.py',
    # 'dataset_cfg/dv_dp20_ssj.py',
    'dataset_cfg/dv_inf_ssj.py',
    'schedule_cfg/schedule.py', 
    'optimizer_cfg/adamw_dev.py',
    'mmdet::_base_/default_runtime.py'
]


pretrained = '/data/yangshuo/work/pretrained/swin_small_patch4_window7_224.pth'  # noqa
num_levels = 4
model = dict(
    num_queries= 300 ,  # num_matching_queries
    num_feature_levels=num_levels,
    data_preprocessor=dict(
        type='RGBT_DetDataPreprocessor',
        mean=[127.05,123.35,116.98,127.05,123.35,116.98,] , 
        std=[56.05,55.41,55.54,56.05,55.41,55.54,],
        bgr_to_rgb=True,
        pad_size_divisor=1),
    backbone=dict(
        _delete_=True,
        type='RGBT_SwinTransformer',
        embed_dims=96,
        depths=[2, 2, 18, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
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
    # neck=dict(
    #     _delete_ = True ,
    #     type = "RGBT_ModalityAgnosticFusionAux" ,
    #     in_channels=[96, 192, 384, 768],
    #     intermediate_dim = 384 ,   # channel mapper的统一调制
    #     out_channels = 256 ,   # out_mapper调制
    #     num_outs = num_levels ,
    #     num_aux_queries = 600 , 
    #     aux_layer  = 3 , 
    #     positional_encoding = dict(num_feats=384 // 2, normalize=True) , 
    # ),
    neck=dict(
        _delete_ = True ,
        type = "RGBT_ModalityAgnosticFusionAux2" ,
        in_channels=[96, 192, 384, 768],
        intermediate_dim = 384 ,   # channel mapper的统一调制
        out_channels = 256 ,   # out_mapper调制
        num_outs = num_levels ,
        num_aux_queries = 600 , 
        query_per_group = 300 ,
        group_num = 2 , 
        fusion_layer = 3 , 
        aux_layer  = 3 , 
        positional_encoding = dict(num_feats=384 // 2, normalize=True) , 
    ),
    aux_query_head = dict(
        _delete_ = True ,
        type='MakimaHead4',
        num_classes=5,
        embed_dims=256,
        query_per_group = 300 ,
        group_num = 2 ,  
        sync_cls_avg_factor=True,
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(type='L1Loss', loss_weight=5.0),
        loss_iou=dict(type='GIoULoss', loss_weight=2.0),
        train_cfg=dict(
            assigner=dict(
                type='HungarianAssigner',
                match_costs=[
                    dict(type='FocalLossCost', weight=2.0),
                    dict(type='BBoxL1Cost', weight=5.0, box_format='xywh'),
                    dict(type='IoUCost', iou_mode='giou', weight=2.0)
                ])),
    ),
    encoder=dict(
        num_layers=3,
        layer_cfg=dict(
            self_attn_cfg=dict(num_levels=num_levels)
        )
    ),
    decoder=dict(
        num_layers=6,
        layer_cfg=dict(
            cross_attn_cfg=dict(num_levels=num_levels)
        )
    ),
    # 类别数目修改
    bbox_head = dict(
        num_classes=5,
    )
)

################################################################################################################################################################
# train_pipeline, NOTE the img_scale and the Pad's size_divisor is different
# from the default setting in mmdet.

train_dataloader = dict(
    batch_size=1,
)

visualizer=dict(type='Visualizer', vis_backends=[dict(type='TensorboardVisBackend')])
# optim_wrapper_cfg = dict(
#     # 累加 16 次参数更新一次
#     accumulative_counts=16
# )


