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


# TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 bash /data/yangshuo/work/tools/dist_train.sh \
#  /data/yangshuo/work/configs/rgbt_dino_prompt_decoder/rgbt_dino_swin_s_addbaseline_modalitydropout100_12e_flir.py  \
#  4 \
#  --work-dir /data/yangshuo/work/work_dir/prompt_decoder/rgbt_swin_dino/20240709/rgbt_dino_swin_s_addbaseline_modalitydropout100_12e_flir_trainval/

TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29500 bash /data/yangshuo/work/tools/dist_test.sh \
 /data/yangshuo/work/configs/rgbt_dino_prompt_decoder/rgbt_dino_swin_s_addbaseline_modalitydropout100_12e_flir.py  \
 /data/yangshuo/work/work_dir/prompt_decoder/rgbt_swin_dino/20240709/rgbt_dino_swin_s_addbaseline_modalitydropout100_12e_flir_trainval/epoch_12.pth \
 4 \
 --work-dir /data/yangshuo/work/work_dir/prompt_decoder/rgbt_swin_dino/20240709/rgbt_dino_swin_s_addbaseline_modalitydropout100_12e_flir_trainval_t_only/
