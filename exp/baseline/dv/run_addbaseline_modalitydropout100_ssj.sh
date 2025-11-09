
# train
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True find_unused_parameters=True TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 \
#   bash /data/yangshuo/work/tools/dist_train.sh \
#  /data/yangshuo/work/configs/2024_11/rgbt_dino_swin_s_addbaseline_modalitydropout20_12e_gaiic_balanced_drop.py  \
#  4 \
#  --work-dir /data/yangshuo/work/work_dir/2024_11/rgbt_swin_s_dino/20241102/ssj_all_keep/


# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1 PORT=29504 \
#   bash /data/yangshuo/work/tools/dist_train.sh \
#  /data/yangshuo/work/configs/baseline/rgbt_dino_swin_s_addbaseline_modalitydropout100_12e_DV_balanced_drop.py  \
#  2 \
#  --work-dir /data/yangshuo/work/work_dir/2024_11/rgbt_swin_s_dino/20241108/DroneVehicle_baseline_dp100/


# vis test
TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1 PORT=29504 bash /data/yangshuo/work/tools/dist_test.sh \
 /data/yangshuo/work/configs/baseline/rgbt_dino_swin_s_addbaseline_modalitydropout100_12e_DV_balanced_drop.py  \
 /data/yangshuo/work/work_dir/2024_11/rgbt_swin_s_dino/20241108/DroneVehicle_baseline_dp100/epoch_12.pth \
 2 \
 --work-dir /data/yangshuo/work/work_dir/2024_11/rgbt_swin_s_dino/20241109/DroneVehicle_baseline_dp100_tir/

# tir test
# TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29501 bash /data/yangshuo/work/tools/dist_test.sh \
#   /data/yangshuo/work/configs/2024_11/rgbt_dino_swin_s_addbaseline_modalitydropout20_12e_gaiic_balanced_drop.py   \
#  /data/yangshuo/work/work_dir/2024_11/rgbt_swin_s_dino/20241102/ssj_all_keep/epoch_12.pth \
#  4 \
#   --work-dir /data/yangshuo/work/work_dir/2024_11/rgbt_swin_s_dino/20241102/ssj_all_keep_t/
