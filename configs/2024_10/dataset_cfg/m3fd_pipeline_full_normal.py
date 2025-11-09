
_base_ = [
    '../../_base_/datasets/M3FD_coco_full.py',
]
dataset_type = 'mmdet_custom.datasets.M3FD_COCO'  # LLVIP采用VOC的格式
data_root = '/data/yangshuo/work/data_coco/M3FD/'
backend_args = None

train_pipeline = [
    dict(type='MultimodalLoadImageFromFile', backend_args=None),
    dict(type='MergeRGBT' ,  drop_probability = 0.1),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(640,512,) , keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputsWithMissingModality')
]

test_pipeline = [
    dict(type='MultimodalLoadImageFromFile', backend_args=None),
    dict(type='MergeRGBT' ,  drop_probability = 0.0),
    dict(type='Resize', scale=(640, 512,), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputsWithMissingModality',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'modality_flag',
                   'scale_factor'))
]


train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    collate_fn = dict(type="modality_dropout_collate") , 
    batch_sampler=dict(type='mmdet.AspectRatioBatchSampler'),
    # num_batch_per_epoch=5,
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
    drop_last=False,
    collate_fn = dict(type="modality_dropout_collate") , 
    sampler=dict(type='DefaultSampler', shuffle=False),
    # num_batch_per_epoch=5,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/val.json',
        data_prefix=dict(img='val/'),
        modal = ["vis" , "inf"] , 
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
    backend_args=backend_args)
test_evaluator = val_evaluator
