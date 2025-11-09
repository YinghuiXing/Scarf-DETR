
import sys
sys.path.append('/data/yangshuo/work')

custom_imports = dict(
    imports=['mmdet_custom.datasets.transforms.transforms',
             'mmdet_custom.datasets.transforms.merge',
             'mmdet_custom.datasets.transforms.data_preprocessor',],
    allow_failed_imports=False)

randomness = dict(seed=2024)

_base_ = [
    '../../model_cfg/ddq.py',
    # 'dataset/flir_dp60_ssj_efficiently.py',
    '../dataset/flir_inf_ssj.py',
    '../../schedule_cfg/schedule.py', 
    '../../optimizer_cfg/adamw_dev.py',
    'mmdet::_base_/default_runtime.py'
]


pretrained = '/data/yangshuo/work/pretrained/swin_large_patch4_window12_384_22k.pth'
load_from = '/data/yangshuo/work/pretrained/dino-5scale_swin-l_8xb2-36e_coco-5486e051.pth'
num_levels = 5
model = dict(
    type='DDQDETR',
    num_queries=900,  # num_matching_queries
    # ratio of num_dense queries to num_queries
    dense_topk_ratio=1.5,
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
        type = "RGBT_ModalityAgnosticFusion3" ,
        in_channels=[192, 384, 768, 1536],
        num_heads=[4, 8, 12, 24],
        kernel_size=1,
        out_channels = 256 ,   
        num_outs = num_levels ,  
        norm_cfg=dict(type='GN', num_groups=32),
        lvl_layers = 2 ,  
        learnable_mask = 32 , 
        init_cfg=dict(type='Pretrained', checkpoint=load_from) , 
    ),
    encoder=dict(
        num_layers=6,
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
        num_classes=3,
    )
)

################################################################################################################################################################
# train_pipeline, NOTE the img_scale and the Pad's size_divisor is different
# from the default setting in mmdet.

train_dataloader = dict(
    batch_size=1,
)

visualizer=dict(type='Visualizer', vis_backends=[dict(type='TensorboardVisBackend')])


