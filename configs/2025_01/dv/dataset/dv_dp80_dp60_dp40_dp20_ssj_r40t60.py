
_base_ = [
    '../../../_base_/datasets/GAIIC_coco_full.py',
]
dataset_type = 'mmdet_custom.datasets.GAIIC_COCO'  # LLVIP采用VOC的格式
data_root = '/data/yangshuo/work/data_coco/GAIIC/'
backend_args = None

image_size = (512, 640)  # w:640 h:512

train_pipeline = [
    dict(type='MultimodalLoadImageFromFile', backend_args=None),
    dict(type='MergeRGBT' ,  drop_probability = 0.8 , drop_weights = [0.4,0.6]),  # drop rgb : 0.1
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='RandomResize',
        scale=image_size,  # ``scale[i][0]`` is for width, and ``scale[i][1]`` is for height.
        ratio_range=(0.8, 1.25),
        keep_ratio=True),
    dict(
        type='RandomCrop',
        crop_type='absolute_range',
        crop_size=image_size,  # (width, height).
        recompute_bbox=True,
        allow_negative_crop=True),
    # dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputsWithMissingModality')
]


train_pipeline2 = [
    dict(type='MultimodalLoadImageFromFile', backend_args=None),
    dict(type='MergeRGBT' ,  drop_probability = 0.6 , drop_weights = [0.4,0.6]),  # drop rgb : 0.1
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='RandomResize',
        scale=image_size,  # ``scale[i][0]`` is for width, and ``scale[i][1]`` is for height.
        ratio_range=(0.8, 1.25),
        keep_ratio=True),
    dict(
        type='RandomCrop',
        crop_type='absolute_range',
        crop_size=image_size,  # (width, height).
        recompute_bbox=True,
        allow_negative_crop=True),
    # dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputsWithMissingModality')
]


train_pipeline3 = [
    dict(type='MultimodalLoadImageFromFile', backend_args=None),
    dict(type='MergeRGBT' ,  drop_probability = 0.4 , drop_weights = [0.4,0.6]),  # drop rgb : 0.1
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='RandomResize',
        scale=image_size,  # ``scale[i][0]`` is for width, and ``scale[i][1]`` is for height.
        ratio_range=(0.8, 1.25),
        keep_ratio=True),
    dict(
        type='RandomCrop',
        crop_type='absolute_range',
        crop_size=image_size,  # (width, height).
        recompute_bbox=True,
        allow_negative_crop=True),
    # dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputsWithMissingModality')
]


train_pipeline4 = [
    dict(type='MultimodalLoadImageFromFile', backend_args=None),
    dict(type='MergeRGBT' ,  drop_probability = 0.2 , drop_weights = [0.4,0.6]),  # drop rgb : 0.1
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='RandomResize',
        scale=image_size,  # ``scale[i][0]`` is for width, and ``scale[i][1]`` is for height.
        ratio_range=(0.8, 1.25),
        keep_ratio=True),
    dict(
        type='RandomCrop',
        crop_type='absolute_range',
        crop_size=image_size,  # (width, height).
        recompute_bbox=True,
        allow_negative_crop=True),
    # dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputsWithMissingModality')
]


 
test_pipeline = [
    dict(type='MultimodalLoadImageFromFile', backend_args=None),
    dict(type='MergeRGBT' ,  drop_probability = 0.0),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale= image_size, keep_ratio=True),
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
    # num_batch_per_epoch=5,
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
    # num_batch_per_epoch=5,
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
one_stage = max_epochs_pipeline // 4 
custom_hooks = [
     dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0002,
        update_buffers=True,
        priority=49),
    dict(
        type='PipelineSwitchHook',
        switch_epoch=one_stage ,
        switch_pipeline=train_pipeline2) , 
    dict(
        type='PipelineSwitchHook',
        switch_epoch=one_stage * 2,
        switch_pipeline=train_pipeline3) , 
    dict(
        type='PipelineSwitchHook',
        switch_epoch=one_stage * 3,
        switch_pipeline=train_pipeline4) , 
]
