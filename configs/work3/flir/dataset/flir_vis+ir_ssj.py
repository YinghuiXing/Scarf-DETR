
dataset_type = 'mmdet_custom.datasets.FLIR_COCO'  
data_root = '/data/yangshuo/work/data_coco/FLIR/'
backend_args = None

image_size = (640, 640)
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomResize',
        scale=image_size,
        ratio_range=(0.8, 1.25),
        keep_ratio=True),
    dict(
        type='RandomCrop',
        crop_type='absolute_range',
        crop_size=image_size,
        recompute_bbox=True,
        allow_negative_crop=True),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(type='PackDetInputs')
]

 
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=image_size, keep_ratio=True),
    # If you don't have a gt annotation, delete the pipeline
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]



train_dataset1 = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file='annotations/train.json',
    data_prefix=dict(img='train/'),
    modal = ["vis"] , 
    filter_cfg=None,
    pipeline=train_pipeline,
    backend_args=backend_args)
train_dataset2 = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file='annotations/train.json',
    data_prefix=dict(img='train/'),
    modal = ["inf"] , 
    filter_cfg=None,
    pipeline=train_pipeline,
    backend_args=backend_args)

val_dataset1 = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file='annotations/val.json',
    data_prefix=dict(img='val/'),
    modal = ["vis"] , 
    filter_cfg=None,
    pipeline=train_pipeline,  # val充当训练集一部分
    backend_args=backend_args)

val_dataset2 = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file='annotations/val.json',
    data_prefix=dict(img='val/'),
    modal = ["inf"] , 
    filter_cfg=None,
    pipeline=train_pipeline,  # val充当训练集一部分
    backend_args=backend_args)

train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='mmdet.AspectRatioBatchSampler'),
    # num_batch_per_epoch=5,
    dataset=dict(
        # _delete_ = True ,
        type="ConcatDataset",
        datasets=[train_dataset1,train_dataset2,val_dataset1,val_dataset2]
    )
)

test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/test.json',
        data_prefix=dict(img='test/'),
        modal = ["vis"] , 
        filter_cfg=None,
        pipeline=test_pipeline,
        backend_args=backend_args)
)
val_dataloader = test_dataloader  


test_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/test.json',
    metric=['bbox'],
    format_only=False,
    classwise=True,
    backend_args=backend_args)

val_evaluator = test_evaluator 