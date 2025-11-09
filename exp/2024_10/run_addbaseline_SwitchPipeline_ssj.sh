# # train
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True find_unused_parameters=True TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 \
#   bash /data/yangshuo/work/tools/dist_train.sh \
#  /data/yangshuo/work/configs/2024_10/rgbt_dino_swin_s_addbaseline_SwitchPipeline_12e_DroneVehicle.py  \
#  4 \
#  --work-dir /data/yangshuo/work/work_dir/2024_10/rgbt_swin_s_dino/20241030/switch_pipeline/


# vis test
# TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 bash /data/yangshuo/work/tools/dist_test.sh \
#  /data/yangshuo/work/configs/2024_10/rgbt_dino_swin_s_addbaseline_SwitchPipeline_12e_DroneVehicle.py  \
#  /data/yangshuo/work/work_dir/2024_10/rgbt_swin_s_dino/20241030/switch_pipeline/epoch_12.pth \
#  4 \
#  --work-dir /data/yangshuo/work/work_dir/2024_10/rgbt_swin_s_dino/20241031/switch_pipeline/

# tir test
TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 bash /data/yangshuo/work/tools/dist_test.sh \
 /data/yangshuo/work/configs/2024_10/rgbt_dino_swin_s_addbaseline_SwitchPipeline_12e_DroneVehicle.py  \
 /data/yangshuo/work/work_dir/2024_10/rgbt_swin_s_dino/20241030/switch_pipeline/epoch_12.pth \
 4 \
 --work-dir /data/yangshuo/work/work_dir/2024_10/rgbt_swin_s_dino/20241031/switch_pipeline/
