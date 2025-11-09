
dataset_type = 'mmdet_custom.datasets.LLVIP_COCO'  
data_root = '/data/yangshuo/work/data_coco/LLVIP/'
backend_args = None


train_pipeline = [
    dict(type='MultimodalLoadImageFromFile', backend_args=None),
    dict(type='MergeRGBT2' ,  drop_probability = 0.6),  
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
    dict(type='MergeRGBT' ,  drop_probability = 1.0 , drop_weights = [0.7,0.3]),  # vis drop 0.3, retain 0.7
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(
        type='PackDetInputsWithMissingModality',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'modality_flag',
                   'scale_factor'))
]
train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    collate_fn = dict(type="modality_dropout_collate2") , 
    sampler=dict(type='DefaultSampler', shuffle=True),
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
    collate_fn = dict(type="modality_dropout_collate") , 
    drop_last=False,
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
    classwise=True,
    backend_args=backend_args)
test_evaluator = val_evaluator
