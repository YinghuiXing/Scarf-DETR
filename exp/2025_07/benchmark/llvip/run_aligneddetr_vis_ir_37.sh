# benchmark test
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29510 bash /data/yangshuo/work/tools/dist_test.sh \
 /data/yangshuo/work/configs/2025_07/llvip/aligndetr/rgbt_aligndetr_swin_l_scarf_dp60_12e_llvip.py\
 /data/yangshuo/work/work_dir/2025_02/llvip/rgbt_swin_l_aligndetr/20250205/scarf_pseudodp60_detraug/epoch_12.pth\
 4 \
 --work-dir /data/yangshuo/work/work_dir/2025_07_29/llvip/aligneddetr_vis_ir_3_7/
