# # train
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True find_unused_parameters=True TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 \
#   bash /data/yangshuo/work/tools/dist_train.sh \
#  /data/yangshuo/work/configs/2024_11/rgbt_dino_swin_s_ModalityAgnosticFusionAux_BalancedModalityDropout20_12e_DroneVehicle.py \
#  4 \
#  --work-dir /data/yangshuo/work/work_dir/2024_11/rgbt_swin_s_dino/20241106/ModalityAgnosticFusionAux/

#  train  do not fine unused parameters
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29510 \
#   bash /data/yangshuo/work/tools/dist_train.sh \
#  /data/yangshuo/work/configs/2025_07/flir/aligndetr/rgbt_aligndetr_swin_s_scarf_dp60_12e_flir_varient2.py\
#  4\
#  --work-dir /data/yangshuo/work/work_dir/2025_07/flir/rgbt_swin_s_aligndetr/20250731/scarf_varient2_pseudodp60/


# vis test
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 bash /data/yangshuo/work/tools/dist_test.sh \
 /data/yangshuo/work/configs/2025_07/flir/aligndetr/rgbt_aligndetr_swin_s_scarf_dp60_12e_flir_varient2.py\
 /data/yangshuo/work/work_dir/2025_07/flir/rgbt_swin_s_aligndetr/20250731/scarf_varient2_pseudodp60/epoch_12.pth\
 4 \
 --work-dir /data/yangshuo/work/work_dir/2025_07/flir/rgbt_swin_s_aligndetr/20250731/scarf_varient2_pseudodp60_ir/



