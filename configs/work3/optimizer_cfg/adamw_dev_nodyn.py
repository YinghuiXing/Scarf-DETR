# # optimizer
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=0.0001,  # 0.0002 for DeformDETR
        weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={'backbone': dict(lr_mult=0.1)} , 
    )
)  # custom_keys contains sampling_offsets and reference_points in DeformDETR  # noqa


########################### 进一步微调
# optimizer
# optim_wrapper = dict(
#     type='OptimWrapper',
#     optimizer=dict(
#         type='AdamW',
#         lr=0.00001,  # 0.0002 for DeformDETR
#         weight_decay=0.0001),
#     clip_grad=dict(max_norm=0.1, norm_type=2),
#     paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.1)})
# )  # custom_keys contains sampling_offsets and reference_points in DeformDETR  # noqa