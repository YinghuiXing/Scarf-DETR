
# # train
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True find_unused_parameters=True TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 \
#   bash /data/yangshuo/work/tools/dist_train.sh \
#  /data/yangshuo/work/configs/2024_11/rgbt_dino_swin_s_ModalityAgnosticFusionAux_BalancedModalityDropout20_12e_DroneVehicle.py \
#  4 \
#  --work-dir /data/yangshuo/work/work_dir/2024_11/rgbt_swin_s_dino/20241106/ModalityAgnosticFusionAux/

#  train  do not fine unused parameters
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 \
#   bash /data/yangshuo/work/tools/dist_train.sh \
#  /data/yangshuo/work/configs/2025_01/flir/dino/rgbt_dino_swin_s_scarf_dp60_12e_flir.py \
#  4 \
#  --work-dir /data/yangshuo/work/work_dir/2025_01/rgbt_swin_s_dino/20250121/train_scarf_pseudodp60_8888/


# # vis test
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 bash /data/yangshuo/work/tools/dist_test.sh \
 /data/yangshuo/work/configs/2025_01/flir/dino/rgbt_dino_swin_s_scarf_dp60_12e_flir.py \
 /data/yangshuo/work/work_dir/2025_01/rgbt_swin_s_dino/20250121/train_scarf_pseudodp60_8888/epoch_12.pth\
 4 \
 --work-dir /data/yangshuo/work/work_dir/2025_01/rgbt_swin_s_dino/20250123/train_scarf_pseudodp60_8888_tir/


