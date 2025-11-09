
# # train
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True find_unused_parameters=True TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 \
#   bash /data/yangshuo/work/tools/dist_train.sh \
#  /data/yangshuo/work/configs/2024_11/rgbt_dino_swin_s_ModalityAgnosticFusionAux_BalancedModalityDropout20_12e_DroneVehicle.py \
#  4 \
#  --work-dir /data/yangshuo/work/work_dir/2024_11/rgbt_swin_s_dino/20241106/ModalityAgnosticFusionAux/

#  train  do not fine unused parameters
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 \
  bash /data/yangshuo/work/tools/dist_train.sh \
 /data/yangshuo/work/configs/2025_02/flir_aligned/aligndetr/rgbt_aligndetr_swin_s_scarf_dp00_12e_flir.py\
 2 \
 --work-dir /data/yangshuo/work/work_dir/2025_01/flir_aligned/rgbt_swin_s_aligndetr/20250130/scarf_pseudodp00/


# vis test
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 bash /data/yangshuo/work/tools/dist_test.sh \
#  /data/yangshuo/work/configs/2025_01/flir_aligned/aligndetr/rgbt_aligndetr_swin_s_scarf_dp00_12e_flir.py\
#  /data/yangshuo/work/work_dir/2025_01/flir_aligned/rgbt_swin_s_aligndetr/20250130/scarf_pseudodp00/epoch_12.pth\
#  4 \
#  --work-dir /data/yangshuo/work/work_dir/2025_01/flir_aligned/rgbt_swin_s_aligndetr/20250131/scarf_pseudodp00_tir/



