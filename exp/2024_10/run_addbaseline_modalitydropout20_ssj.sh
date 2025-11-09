# bash /data/yangshuo/work/tools/dist_train.sh /data/yangshuo/work/configs/rgbt_dino/dino_rgbt_swin_l_12e.py 4 --work-dir /data/yangshuo/work/work_dir/ms_detr/

# CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29510 bash /data/yangshuo/work/tools/dist_train.sh \
#  /data/yangshuo/work/configs/rgbt_dino_prompt_decoder/rgbt_dino_swin_l_promptdecoder_12e.py  \
#  4  \
#  --work-dir /data/yangshuo/work/work_dir/prompt_decoder/rgbt_swin_dino


# TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=2 PORT=29510 bash /data/yangshuo/work/tools/dist_train.sh \
#  /data/yangshuo/work/configs/rgbt_dino_prompt_decoder/rgbt_dino_swin_l_promptdecoder_12e.py  \
#  1 \
#  --work-dir /data/yangshuo/work/work_dir/prompt_decoder/rgbt_swin_dino

# TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=2 python /data/yangshuo/work/tools/train.py \
#  /data/yangshuo/work/configs/rgbt_dino_prompt_decoder/rgbt_dino_swin_l_promptdecoder_12e.py \
#  --work-dir /data/yangshuo/work/work_dir/prompt_decoder/rgbt_swin_dino


# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True find_unused_parameters=True TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 \
#   bash /data/yangshuo/work/tools/dist_train.sh \
#  /data/yangshuo/work/configs/2024_10/rgbt_dino_swin_s_addbaseline_modalitydropout20_12e_gaiic_balanced_drop.py  \
#  4 \
#  --work-dir /data/yangshuo/work/work_dir/2024_10/rgbt_swin_s_dino/20241031/fix_random/


# vis test
# TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 bash /data/yangshuo/work/tools/dist_test.sh \
#  /data/yangshuo/work/configs/2024_10/rgbt_dino_swin_s_addbaseline_modalitydropout20_12e_gaiic_balanced_drop.py  \
#  /data/yangshuo/work/work_dir/2024_10/rgbt_swin_s_dino/20241031/fix_random/epoch_12.pth \
#  4 \
#  --work-dir /data/yangshuo/work/work_dir/2024_10/rgbt_swin_s_dino/20241031/fix_random_test_vis/

# tir test
TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 bash /data/yangshuo/work/tools/dist_test.sh \
 /data/yangshuo/work/configs/2024_10/rgbt_dino_swin_s_addbaseline_modalitydropout20_12e_gaiic_balanced_drop.py   \
 /data/yangshuo/work/work_dir/2024_10/rgbt_swin_s_dino/20241031/fix_random/epoch_12.pth \
 4 \
   --work-dir /data/yangshuo/work/work_dir/2024_10/rgbt_swin_s_dino/20241031/fix_random_test_tir/
