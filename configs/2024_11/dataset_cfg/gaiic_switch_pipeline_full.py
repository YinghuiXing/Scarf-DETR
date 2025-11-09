
_base_ = [
    '../../_base_/datasets/GAIIC_coco_full.py',
]
dataset_type = 'mmdet_custom.datasets.GAIIC_COCO'  # LLVIP采用VOC的格式
data_root = '/data/yangshuo/work/data_coco/GAIIC/'
backend_args = None

train_pipeline = [
    dict(type='MultimodalLoadImageFromFile', backend_args=None),
    dict(type='MergeRGBT' ,  drop_probability = 0.25),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoice',
        transforms=[
            [
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ],
            [
                dict(
                    type='RandomChoiceResize',
                    # The radio of all image in train dataset < 7
                    # follow the original implement
                    scales=[(400, 4200), (500, 4200), (600, 4200)],
                    keep_ratio=True),
                dict(
                    type='RandomCrop',
                    crop_type='absolute_range',
                    crop_size=(384, 600),
                    allow_negative_crop=True),
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ]
        ]),
    dict(type='PackDetInputsWithMissingModality')
]

train_pipeline2 = [
    dict(type='MultimodalLoadImageFromFile', backend_args=None),
    dict(type='MergeRGBT' ,  drop_probability = 0.1),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoice',
        transforms=[
            [
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ],
            [
                dict(
                    type='RandomChoiceResize',
                    # The radio of all image in train dataset < 7
                    # follow the original implement
                    scales=[(400, 4200), (500, 4200), (600, 4200)],
                    keep_ratio=True),
                dict(
                    type='RandomCrop',
                    crop_type='absolute_range',
                    crop_size=(384, 600),
                    allow_negative_crop=True),
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ]
        ]),
    dict(type='PackDetInputsWithMissingModality')
]
 
test_pipeline = [
    dict(type='MultimodalLoadImageFromFile', backend_args=None),
    dict(type='MergeRGBT' ,  drop_probability = 0.0),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    # If you don't have a gt annotation, delete the pipeline
    dict(
        type='PackDetInputsWithMissingModality',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'modality_flag',
                   'scale_factor'))
]

train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    collate_fn = dict(type="modality_dropout_collate") , 
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='mmdet.AspectRatioBatchSampler'),
    # num_batch_per_epoch=5,  # 仅限调试使用
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/train.json',
        data_prefix=dict(img='train/'),
        modal = ["rgb" , "tir"] , 
        filter_cfg=None,
        pipeline=train_pipeline,
        backend_args=backend_args)
)


val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    collate_fn = dict(type="modality_dropout_collate") , 
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    # num_batch_per_epoch=5,  # 仅限调试使用
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/val.json',
        data_prefix=dict(img='val/'),
        modal = ["rgb" , "tir"] , 
        filter_cfg=None,
        pipeline=test_pipeline,
        backend_args=backend_args)
)
test_dataloader = val_dataloader



val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/val.json',
    metric=['bbox'],
    format_only=False,
    classwise=True,
    backend_args=backend_args)
test_evaluator = val_evaluator

########################################
# hook 
max_epochs_pipeline = 12   # 已经被定义了 这里通过注释说明一下
stage2_num_epochs = 10 
custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0002,
        update_buffers=True,
        priority=49),
    dict(
        type='PipelineSwitchHook',
        switch_epoch=max_epochs_pipeline - stage2_num_epochs,
        switch_pipeline=train_pipeline2)
]
