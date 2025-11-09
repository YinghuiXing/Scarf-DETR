'''
    双光DINO(一个swin-large独立的backbone)
    双光的配置文件
    backbone : swin
'''
import sys
sys.path.append('/data/yangshuo/work')

custom_imports = dict(
    imports=['mmdet_custom.datasets.gaiic',
             'mmdet_custom.datasets.transforms.transforms',
             'mmdet_custom.datasets.transforms.merge',
             'mmdet_custom.datasets.transforms.data_preprocessor',
             'mmdet_custom.models.backbones',
             'mmdet_custom.models.necks'],
    allow_failed_imports=False)

_base_ = [
    'model_cfg/dino_resnet_base.py',
    'dataset_cfg/pipeline_full.py',
    'schedule_cfg/schedule.py', 
    'optimizer_cfg/adamw.py',
    'mmdet::_base_/default_runtime.py'
]

pretrained = '/data/yangshuo/work/pretrained/swin_large_patch4_window12_384_22k.pth'  # noqa
num_levels = 4
model = dict(
    num_feature_levels=num_levels,
    data_preprocessor=dict(
        type='RGBT_DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53, 123.675, 116.28, 103.53 ],
        std=[58.395, 57.12, 57.375 , 58.395, 57.12, 57.375],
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
        # init_cfg=None,
        init_cfg=dict(type='Pretrained', checkpoint=pretrained)
    ),
    neck=dict(
        _delete_ = True ,
        type = "RGBT_HierarchicalPromptingDecoder" ,
        in_channels=[192, 384, 768, 1536],
        decoder_embed_dim = 256 ,  # hidden dim 
        out_channels = 256 , 
        # scenery_token = [25,20,15,10] ,  
        scenery_token = [32,24,16,8] ,  # 改成2的幂次  [64 32 16 8]占用过大   [32,24,16,8]相比之前节省了3G显存
        decoder_depths = [6,6,6,6] , 
    ),
    encoder=dict(layer_cfg=dict(self_attn_cfg=dict(num_levels=num_levels))),
    decoder=dict(layer_cfg=dict(cross_attn_cfg=dict(num_levels=num_levels))),
    # 类别数目修改
    bbox_head = dict(
        num_classes=5,
    )
)

################################################################################################################################################################
# train_pipeline, NOTE the img_scale and the Pad's size_divisor is different
# from the default setting in mmdet.


# test_evaluator = dict(
#         type='VOCMetric',
#         metric='mAP',
#         eval_mode='11points',
# )

# test_evaluator = dict(
#     _delete_ = True,
#     type='CocoMetric',
#     metric=['bbox'],
#     format_only=True,
#     ann_file='/data/yangshuo/work/exp/comp/convert_coco/out_vis.json',
#     # ann_file='/data/yangshuo/work/data/GAIIC/Annotations_val',
#     outfile_prefix='/data/yangshuo/work/work_dir/comp/20240417_test')

train_dataloader = dict(
    batch_size=2,
)
# optim_wrapper_cfg = dict(
#     # 累加 16 次参数更新一次
#     accumulative_counts=16
# )


# test_evaluator = dict(
#     _delete_ = True,
#     type='CocoMetric',
#     metric=['bbox'],
#     format_only=True,
#     ann_file='/data/yangshuo/work/exp/comp/convert_coco/out_t.json',
#     outfile_prefix='/data/yangshuo/work/work_dir/comp/20240420_test/rgbt_dual_stream')