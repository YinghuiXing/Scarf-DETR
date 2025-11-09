# # train
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True find_unused_parameters=True TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 \
#   bash /data/yangshuo/work/tools/dist_train.sh \
#  /data/yangshuo/work/configs/2024_11/rgbt_dino_swin_s_addbaseline_SwitchPipeline_12e_DroneVehicle.py  \
#  4 \
#  --work-dir /data/yangshuo/work/work_dir/2024_11/rgbt_swin_s_dino/20241104/switch_pipeline_6s_6k/


# vis test
TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 bash /data/yangshuo/work/tools/dist_test.sh \
 /data/yangshuo/work/configs/2024_11/rgbt_dino_swin_s_addbaseline_SwitchPipeline_12e_DroneVehicle.py    \
 /data/yangshuo/work/work_dir/2024_11/rgbt_swin_s_dino/20241104/switch_pipeline_6s_6k/epoch_12.pth \
 4 \
  --work-dir /data/yangshuo/work/work_dir/2024_11/rgbt_swin_s_dino/20241104/switch_pipeline_6s_6k/

# tir test
# TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 bash /data/yangshuo/work/tools/dist_test.sh \
#  /data/yangshuo/work/configs/2024_11/rgbt_dino_swin_s_addbaseline_SwitchPipeline_12e_DroneVehicle.py  \
#  /data/yangshuo/work/work_dir/2024_11/rgbt_swin_s_dino/20241103/switch_pipeline_2keep_10single/epoch_12.pth \
#  4 \
#  --work-dir /data/yangshuo/work/work_dir/2024_11/rgbt_swin_s_dino/20241103/switch_pipeline_2keep_10single/
