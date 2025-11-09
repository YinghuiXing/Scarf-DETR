'''
    双光DINO(一个swin-small独立的backbone)
    双光的配置文件
    backbone : swin
'''
import sys
sys.path.append('/data/yangshuo/work')

custom_imports = dict(
    imports=['mmdet_custom.datasets.m3fd_coco',
             'mmdet_custom.datasets.transforms.transforms',
             'mmdet_custom.datasets.transforms.merge',
             'mmdet_custom.datasets.transforms.data_preprocessor',
             'mmdet_custom.models.backbones',
             'mmdet_custom.models.necks'],
    allow_failed_imports=False)

_base_ = [
    'model_cfg/dino_resnet_base.py',
    'dataset_cfg/m3fd_pipeline_full.py',
    'schedule_cfg/schedule.py', 
    'optimizer_cfg/adamw.py',
    'mmdet::_base_/default_runtime.py'
]

pretrained = '/data/yangshuo/work/pretrained/swin_tiny_patch4_window7_224.pth'  # noqa
num_levels = 4
model = dict(
    num_feature_levels=num_levels,
    data_preprocessor=dict(
        # type='DetDataPreprocessor',
        # mean=[127.05, 123.35, 116.98],
        # std=[56.05, 55.41, 55.54 ],
        # # mean=[0, 0, 0],
        # # std=[1, 1, 1 ],
        # bgr_to_rgb=True,
        # pad_size_divisor=1),
        type='RGBT_DetDataPreprocessor',
        # mean=[123.675, 116.28, 103.53, 130.43, 130.43, 130.43] , 
        # std=[58.395, 57.12, 57.375 , 53.71, 53.71, 53.71],
        mean=[106.5, 106.7, 104.7, 106.5, 106.7, 104.7] , 
        std=[49.85, 50.4, 52.05 , 49.85, 50.4, 52.05],
        bgr_to_rgb=True,
        pad_size_divisor=1),
    backbone=dict(
        _delete_=True,
        type='RGBT_SwinTransformer',
        embed_dims=96,
        depths=[2, 2,  6,  2],  # tiny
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
    neck=dict(
        type = "RGBT_AddBaselineChannelMapper" ,
        in_channels=[96, 192, 384, 768],
        out_channels = 256 , 
        num_outs = num_levels ,
    ),
    encoder=dict(layer_cfg=dict(self_attn_cfg=dict(num_levels=num_levels))),
    decoder=dict(layer_cfg=dict(cross_attn_cfg=dict(num_levels=num_levels))),
    # 类别数目修改
    bbox_head = dict(
        num_classes=6,
    )
)

################################################################################################################################################################
# train_pipeline, NOTE the img_scale and the Pad's size_divisor is different
# from the default setting in mmdet.

train_dataloader = dict(
    batch_size=2,
)
# optim_wrapper_cfg = dict(
#     # 累加 16 次参数更新一次
#     accumulative_counts=16
# )
visualizer=dict(type='Visualizer', vis_backends=[dict(type='TensorboardVisBackend')])
# vis_backends = [dict(type='LocalVisBackend')]
# visualizer = dict(
#     type='DetLocalVisualizer',
#     vis_backends=vis_backends,
#     name='visualizer')