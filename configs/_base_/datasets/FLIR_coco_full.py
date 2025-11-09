# Copyright (c) OpenMMLab. All rights reserved.
# dataset settings

dataset_type = 'mmdet_custom.datasets.FLIR_COCO'  
data_root = '/data/yangshuo/work/data_coco/FLIR/'
backend_args = None

train_pipeline = [
    dict(type='MultimodalLoadImageFromFile', backend_args=None),
    dict(type='MergeRGBT' ,  drop_probability = 0.1),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(1280, 1024), keep_ratio=True),  # scale : w , h
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputsWithMissingModality')
]

test_pipeline = [
    dict(type='MultimodalLoadImageFromFile', backend_args=None),
    dict(type='MergeRGBT' ,  drop_probability = 0.0),
    dict(type='Resize', scale=(1280, 1024), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputsWithMissingModality',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'modality_flag'
                   'scale_factor'))
]


train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    collate_fn = dict(type="modality_dropout_collate") , 
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='mmdet.AspectRatioBatchSampler'),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/train.json',
        data_prefix=dict(img='train/'),
        modal = ["vis" , "inf"] , 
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
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/val.json',
        data_prefix=dict(img='val/'),
        modal = ["vis" , "inf"] , 
        filter_cfg=None,
        pipeline=train_pipeline,
        backend_args=backend_args)
)

test_dataloader =  dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    collate_fn = dict(type="modality_dropout_collate") , 
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/test.json',
        data_prefix=dict(img='test/'),
        modal = ["vis" , "inf"] , 
        filter_cfg=None,
        pipeline=train_pipeline,
        backend_args=backend_args)
)


val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/val.json',
    metric=['bbox'],
    format_only=False,
    backend_args=backend_args)

test_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/test.json',
    metric=['bbox'],
    format_only=False,
    backend_args=backend_args)
