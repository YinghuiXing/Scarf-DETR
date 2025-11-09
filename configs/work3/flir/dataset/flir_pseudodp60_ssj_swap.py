
dataset_type = 'mmdet_custom.datasets.FLIR_COCO'  
data_root = '/data/yangshuo/work/data_coco/FLIR/'
backend_args = None


image_size = (640, 640)  #

train_pipeline1 = [
    dict(type='MultimodalLoadImageFromFile', backend_args=None),
    dict(type='MergeRGBT2' ,  drop_probability = 0.6),  
    dict(type='RGBT_Swap' ,  swap_probability=0.2 , swap_ratio = 0.1), 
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
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputsWithMissingModality')
]

train_pipeline2 = [
    dict(type='MultimodalLoadImageFromFile', backend_args=None),
    dict(type='MergeRGBT2' ,  drop_probability = 0.6),  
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
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputsWithMissingModality')
]


 
test_pipeline = [
    dict(type='MultimodalLoadImageFromFile', backend_args=None),
    dict(type='MergeRGBT2' ,  drop_probability = 0.0),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale= image_size, keep_ratio=True),
    # If you don't have a gt annotation, delete the pipeline
    dict(
        type='PackDetInputsWithMissingModality',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'modality_flag',
                   'scale_factor'))
]



train_dataset = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file='annotations/train.json',
    data_prefix=dict(img='train/'),
    modal = ["vis" , "inf"] , 
    filter_cfg=None,
    pipeline=train_pipeline1,
    backend_args=backend_args)

val_dataset = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file='annotations/val.json',
    data_prefix=dict(img='val/'),
    modal = ["vis" , "inf"] , 
    filter_cfg=None,
    pipeline=train_pipeline1,  # val充当训练集一部分
    backend_args=backend_args)

train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    collate_fn = dict(type="modality_dropout_collate2") , 
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='mmdet.AspectRatioBatchSampler'),
    # num_batch_per_epoch=5,
    dataset=dict(
        type="ConcatDataset",
        datasets=[train_dataset,val_dataset]
    )
)



test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    collate_fn = dict(type="modality_dropout_collate2") , 
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/test.json',
        data_prefix=dict(img='test/'),
        modal = ["vis" ,"inf"] , 
        filter_cfg=None,
        pipeline=test_pipeline,
        backend_args=backend_args)
)
val_dataloader = test_dataloader




test_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/test.json',
    metric=['bbox'],
    classwise=True,
    format_only=False,
    backend_args=backend_args)

val_evaluator = test_evaluator


# hook 
custom_hooks = [
    dict(
        type='PipelineSwitchHook',
        switch_epoch=2,
        switch_pipeline=train_pipeline2)
]
